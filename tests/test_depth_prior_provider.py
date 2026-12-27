# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Licence-safe depth/normal provider selection, cache key and normals cache (round 6, WP1)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from samcloud.colmap import depth_prior as dp
from samcloud.colmap.plane_fill import View, write_colmap_array
from samcloud.core.configuration import load_global_config
from samcloud.engine import pipeline

SIZE = 64


class _FakeEstimator:
    """Tiny deterministic provider so the tests never load a real neural network."""

    provider = "depth_anything_v2"

    def __init__(self, *, value: float = 2.0, supports_normals: bool = True) -> None:
        self.model = "large"
        self.value = float(value)
        self.supports_normals = supports_normals
        self.normal_calls = 0

    def predict(self, image_bgr: np.ndarray) -> np.ndarray:
        return np.full(image_bgr.shape[:2], self.value, dtype=np.float32)

    def predict_normals(self, image_bgr: np.ndarray) -> np.ndarray:
        self.normal_calls += 1
        return np.tile(np.array([0.0, 0.0, 1.0], np.float32), (*image_bgr.shape[:2], 1))


def _view(name: str = "a.png") -> View:
    return View(
        0, name, np.eye(3), np.zeros(3), 50.0, 50.0, SIZE / 2, SIZE / 2, SIZE, SIZE
    )


def _dense(tmp_path: Path, name: str = "a.png") -> Path:
    dense = tmp_path / "dense"
    (dense / "images").mkdir(parents=True)
    (dense / "stereo" / "depth_maps").mkdir(parents=True)
    (dense / "images" / name).write_bytes(b"image")
    write_colmap_array(
        dense / "stereo" / "depth_maps" / f"{name}.geometric.bin",
        np.full((SIZE, SIZE), 2.0, dtype=np.float32),
    )
    return dense


def _settings(**extra) -> dict:
    return {**dp.DEFAULTS, "min_fit_pixels": 100, **extra}


def _args(**extra) -> SimpleNamespace:
    values = dict(
        class_set="indoor", depth_fill="1", depth_model=None, capture_type="camera"
    )
    values.update(extra)
    return SimpleNamespace(**values)


def _write_cache(dense: Path, provider: str, model: str, normals: bool) -> None:
    (dense / "depth_prior").mkdir(parents=True, exist_ok=True)
    np.save(dense / "depth_prior" / "a.png.npy", np.zeros((2, 2), np.float16))
    if normals:
        (dense / "depth_normals").mkdir(parents=True, exist_ok=True)
        np.save(dense / "depth_normals" / "a.png.npy", np.zeros((2, 2, 3), np.float16))
    (dense / "depth_prior.json").write_text(
        json.dumps({"provider": provider, "model": model, "tokens": list(dp.MOGE2_TOKENS), "normals": normals}),
        encoding="utf-8",
    )


# ------------------------------------------------------------------ defaults and config selection


def test_default_config_and_defaults_select_moge2() -> None:
    config = load_global_config("colmap.yml")["depth_prior"]
    for settings in (config, dp.DEFAULTS):
        assert settings["usage"] == "commercial"
        assert settings["commercial_model"] == "moge2"
        assert dp.resolve_depth_model(settings) == ("moge2", "large")
        assert settings["normals"] is False
    resolved = pipeline._depth_prior_settings(_args())
    assert (resolved["provider"], resolved["model"]) == ("moge2", "large")


@pytest.mark.parametrize(("usage", "commercial", "project_usage", "override", "expected"), [
    ("commercial", "moge2", None, None, ("moge2", "large")),
    ("commercial", "v2_small", None, "auto", ("depth_anything_v2", "small")),
    ("non_commercial", "v2_small", None, "auto", ("depth_anything_v2", "large")),
    ("non_commercial", "moge2", "commercial", None, ("moge2", "large")),
    ("commercial", "v2_small", "non_commercial", "small", ("depth_anything_v2", "large")),
    ("non_commercial", "moge2", None, "small", ("depth_anything_v2", "small")),
    ("commercial", "moge2", None, "large", ("depth_anything_v2", "large")),
    ("commercial", "v2_small", "commercial", "moge2", ("moge2", "large")),
    ("commercial", "moge2", "commercial", "small", ("depth_anything_v2", "small")),
    ("non_commercial", "moge2", None, "off", None),
    ("commercial", "v2_small", "commercial", "off", None),
])
def test_pipeline_resolves_project_and_global_choices(
    monkeypatch, usage, commercial, project_usage, override, expected,
) -> None:
    config = {"usage": usage, "commercial_model": commercial, "normals": True}
    monkeypatch.setattr(pipeline, "load_global_config", lambda _: {"depth_prior": config})
    settings = pipeline._depth_prior_settings(_args(depth_usage=project_usage, depth_model=override))
    if expected is None:
        assert settings is None
    else:
        assert (settings["provider"], settings["model"]) == expected
        assert settings["normals"] is True


def test_large_override_with_explicit_commercial_usage_uses_commercial_model() -> None:
    with pytest.warns(UserWarning, match="V2 Large is non-commercial"):
        assert dp.resolve_depth_model({}, "commercial", "large") == ("moge2", "large")


@pytest.mark.parametrize("model", ["large", "small", "moge2", "off"])
@pytest.mark.parametrize("usage", ["non_commercial", "commercial"])
def test_cli_accepts_usage_and_model(usage, model) -> None:
    args = pipeline._argument_parser().parse_args(["--outdir", ".", "--depth-model", model, "--depth-usage", usage])
    assert (args.depth_usage, args.depth_model) == (usage, model)


@pytest.mark.parametrize("option", [
    ["--depth-model", "base"], ["--depth-provider", "depth_anything_v3"], ["--depth-usage", "other"],
])
def test_cli_rejects_unsupported_choices(option) -> None:
    with pytest.raises(SystemExit) as error:
        pipeline._argument_parser().parse_args(["--outdir", ".", *option])
    assert error.value.code == 2


@pytest.mark.parametrize(("refinement", "expected"), [
    ({}, ("moge2", "large")),
    ({"depth_model": "large"}, ("depth_anything_v2", "large")),
    ({"depth_model": "large", "depth_usage": "non_commercial"}, ("depth_anything_v2", "large")),
    ({"depth_model": "auto", "depth_usage": "commercial"}, ("moge2", "large")),
    ({"depth_model": "small"}, ("depth_anything_v2", "small")),
    ({"depth_model": "moge2", "depth_usage": "commercial"}, ("moge2", "large")),
    ({"depth_model": "off"}, None),
])
def test_app_command_passes_project_choice_to_pipeline(tmp_path, refinement, expected) -> None:
    from samcloud.app.processing import ProcessingManager

    project = {"settings": {"refinement": refinement, "classification": {"class_set": "indoor"}}}
    command = ProcessingManager._pipeline_command(object(), tmp_path, project, "none")
    args = pipeline._argument_parser().parse_args(command[3:])
    assert args.depth_usage == refinement.get("depth_usage")
    choice = pipeline._depth_prior_settings(args)
    assert ((choice["provider"], choice["model"]) if choice else None) == expected


def test_non_indoor_or_switched_off_prior_is_inactive() -> None:
    assert pipeline._depth_prior_settings(_args(class_set="outdoor")) is None
    assert pipeline._depth_prior_settings(_args(depth_fill="0")) is None


# ------------------------------------------------------------------ validation and missing weights


def test_validation_rejects_removed_models_and_unknown_provider() -> None:
    assert dp.validate_settings(
        {"provider": "depth_anything_v2", "model": "large"}
    ) == (
        "depth_anything_v2",
        "large",
        False,
    )
    with pytest.raises(ValueError, match="use small or large"):
        dp.validate_settings({"provider": "depth_anything_v2", "model": "base"})
    with pytest.raises(ValueError, match="use depth_anything_v2, moge2"):
        dp.validate_settings({"provider": "depth_anything_v3", "model": "large"})
    with pytest.raises(ValueError, match="unknown depth provider"):
        dp.validate_settings({"provider": "not-a-provider", "model": "small"})


def test_missing_moge2_weights_give_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dp, "MOGE2_WEIGHTS_DIRECTORY", tmp_path / "moge")
    moge_reason = dp.availability({"provider": "moge2", "model": "large"})
    assert (
        moge_reason is not None
        and "MoGe-2 weights missing" in moge_reason
        and "vitl-normal" in moge_reason
    )
    with pytest.raises(FileNotFoundError, match="vitl-normal"):
        dp.create_estimator({"provider": "moge2", "model": "large", "normals": False})


def test_missing_provider_is_reported_instead_of_crashing() -> None:
    reason = dp.availability({"provider": "not-a-provider", "model": "small"})
    assert reason is not None and "unknown depth provider" in reason


# ------------------------------------------------------------------ cache key


def test_cache_key_differs_by_provider_model_and_normals(tmp_path: Path) -> None:
    dense = tmp_path / "dense"
    _write_cache(dense, "depth_anything_v2", "large", False)
    same = {"provider": "depth_anything_v2", "model": "large", "normals": False}
    assert dp.prior_cache_matches(dense, same)
    assert not dp.prior_cache_matches(dense, {**same, "provider": "moge2"})
    assert not dp.prior_cache_matches(dense, {**same, "model": "small"})
    assert not dp.prior_cache_matches(dense, {**same, "normals": True})

    # Reports written before round 6 have no provider and must never be reused.
    (dense / "depth_prior.json").write_text(
        json.dumps({"model": "large"}), encoding="utf-8"
    )
    assert not dp.prior_cache_matches(dense, same)


def test_cache_with_normals_requires_the_normals_files(tmp_path: Path) -> None:
    dense = tmp_path / "dense"
    _write_cache(dense, "moge2", "large", True)
    settings = {"provider": "moge2", "model": "large", "normals": True}
    assert dp.prior_cache_matches(dense, settings)

    (dense / "depth_normals" / "a.png.npy").unlink()
    assert not dp.prior_cache_matches(dense, settings)


# ------------------------------------------------------------------ normals cache


def test_normals_off_writes_no_normals_files(tmp_path: Path) -> None:
    dense = _dense(tmp_path)
    estimator = _FakeEstimator()
    report = dp.compute_depth_priors(
        dense,
        [_view()],
        _settings(normals=False),
        estimator=estimator,
        image_reader=lambda _path: np.zeros((SIZE, SIZE, 3), np.uint8),
    )
    assert (dense / "depth_prior" / "a.png.npy").is_file()
    assert not (dense / "depth_normals").exists()
    assert report["normals"] is False and report["normals_views"] == 0
    assert estimator.normal_calls == 0
    saved = json.loads((dense / "depth_prior.json").read_text(encoding="utf-8"))
    assert saved["provider"] == "depth_anything_v2"
    assert saved["model"] == "large"
    assert saved["normals"] is False


def test_normals_on_writes_one_file_per_aligned_view(tmp_path: Path) -> None:
    dense = _dense(tmp_path)
    estimator = _FakeEstimator()
    report = dp.compute_depth_priors(
        dense,
        [_view()],
        _settings(normals=True),
        estimator=estimator,
        image_reader=lambda _path: np.zeros((SIZE, SIZE, 3), np.uint8),
    )
    normals = np.load(dense / "depth_normals" / "a.png.npy")
    assert normals.shape == (SIZE, SIZE, 3)
    assert report["normals"] is True and report["normals_views"] == 1
    assert estimator.normal_calls == 1


def test_normals_requested_but_unsupported_writes_nothing(tmp_path: Path) -> None:
    dense = _dense(tmp_path)
    estimator = _FakeEstimator(supports_normals=False)
    report = dp.compute_depth_priors(
        dense,
        [_view()],
        _settings(normals=True),
        estimator=estimator,
        image_reader=lambda _path: np.zeros((SIZE, SIZE, 3), np.uint8),
    )
    assert not (dense / "depth_normals").exists()
    assert report["normals_requested"] is True
    assert report["normals"] is False and report["normals_views"] == 0
    assert estimator.normal_calls == 0
    # A depth-only cache is still reusable when normals were requested but the provider has no head.
    assert dp.prior_cache_matches(dense, _settings(provider="depth_anything_v2", model="large", normals=True))


@pytest.mark.parametrize("old", ["base", "depth_anything_v3"])
def test_removed_project_model_follows_config_with_warning(old) -> None:
    with pytest.warns(UserWarning, match=old):
        assert dp.resolve_depth_model({"usage": "commercial"}, depth_model=old) == ("moge2", "large")


def test_removed_config_model_uses_new_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    config = {"provider": "depth_anything_v3", "model": "base", "commercial_model": "v2_small"}
    monkeypatch.setattr(pipeline, "load_global_config", lambda _: {"depth_prior": config})
    with pytest.warns(UserWarning, match="Using usage and commercial_model"):
        settings = pipeline._depth_prior_settings(_args(depth_usage="commercial"))
    assert (settings["provider"], settings["model"]) == ("depth_anything_v2", "small")


def test_moge2_checkpoint_is_the_local_model_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dp, "MOGE2_WEIGHTS_DIRECTORY", tmp_path / "moge2")
    directory = tmp_path / "moge2" / "moge-2-vitl-normal"
    directory.mkdir(parents=True)
    checkpoint = directory / "model.pt"
    checkpoint.write_bytes(b"weights")
    assert dp.moge2_checkpoint("large") == checkpoint

    other = tmp_path / "moge2" / "vitl-normal"
    other.mkdir(parents=True)
    (other / "unrelated.pt").write_bytes(b"other")
    reason = dp.availability({"provider": "moge2", "model": "large"})
    assert reason is not None and "weights missing" in reason


def test_missing_moge_package_gives_a_skip_reason(tmp_path, monkeypatch) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    monkeypatch.setattr(dp, "moge2_checkpoint", lambda _: checkpoint)
    monkeypatch.setattr(dp.importlib.util, "find_spec", lambda _: None)
    assert "package 'moge' is not installed" in dp.availability({"usage": "commercial"})


def test_moge2_primary_layout_resolves_for_large(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dp, "MOGE2_WEIGHTS_DIRECTORY", tmp_path / "moge2")
    directory = tmp_path / "moge2" / "vitl-normal"
    directory.mkdir(parents=True)
    checkpoint = directory / "model.pt"
    checkpoint.write_bytes(b"weights")
    assert dp.moge2_directory("large") == directory
    assert dp.moge2_checkpoint("large") == checkpoint


def test_safe_torch_load_uses_weights_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    calls: list[tuple[str, object, bool]] = []

    def fake_load(path, map_location=None, *, weights_only=False):
        calls.append((str(path), map_location, weights_only))
        return {"ok": True}

    monkeypatch.setattr(torch, "load", fake_load)
    assert dp._safe_torch_load(tmp_path / "model.pt") == {"ok": True}
    assert calls == [(str(tmp_path / "model.pt"), "cpu", True)]


def test_moge2_provider_loads_checkpoint_itself_with_weights_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    import types

    import torch

    wrapped = {"model_config": {"encoder": {"backbone": "dinov2_vitl14"}}, "model": {"w": 1}}
    bare = {"w": torch.zeros(1)}
    payloads = [wrapped, bare]
    calls: list[tuple[str, object, bool]] = []

    def fake_load(path, map_location=None, *, weights_only=False):
        calls.append((str(path), map_location, weights_only))
        return payloads.pop(0)

    class FakeMoGeModel:
        instances: list["FakeMoGeModel"] = []

        def __init__(self, **config):
            self.config = config
            self.state = None
            self.strict = None
            self.instances.append(self)

        def load_state_dict(self, state, strict=True):
            self.state = state
            self.strict = strict
            return [], []

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            return self

    moge = types.ModuleType("moge")
    model_module = types.ModuleType("moge.model")
    v2_module = types.ModuleType("moge.model.v2")
    v2_module.MoGeModel = FakeMoGeModel
    moge.model = model_module
    model_module.v2 = v2_module
    monkeypatch.setitem(sys.modules, "moge", moge)
    monkeypatch.setitem(sys.modules, "moge.model", model_module)
    monkeypatch.setitem(sys.modules, "moge.model.v2", v2_module)
    monkeypatch.setattr(torch, "load", fake_load)
    monkeypatch.setattr(dp, "availability", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(dp, "moge2_checkpoint", lambda _model: tmp_path / "model.pt")

    dp.MoGe2Provider("large", device="cpu")
    dp.MoGe2Provider("large", device="cpu")

    assert calls == [(str(tmp_path / "model.pt"), "cpu", True)] * 2
    wrapped_model, bare_model = FakeMoGeModel.instances
    assert wrapped_model.config == wrapped["model_config"]
    assert wrapped_model.state is wrapped["model"]
    assert wrapped_model.strict is False
    assert bare_model.state is bare
    assert {"encoder", "neck", "points_head", "normal_head", "mask_head", "scale_head"} <= set(bare_model.config)


def test_new_depth_and_normals_never_write_into_the_cache(tmp_path: Path) -> None:
    import os

    dense = _dense(tmp_path)
    linked = {}
    for folder in ("depth_prior", "depth_normals"):
        (dense / folder).mkdir()
        np.save(dense / folder / "a.png.npy", np.zeros((2, 2), np.float16))
        linked[tmp_path / f"{folder}.npy"] = (dense / folder / "a.png.npy").read_bytes()
        os.link(dense / folder / "a.png.npy", tmp_path / f"{folder}.npy")
    dp.compute_depth_priors(dense, [_view()], _settings(normals=True), estimator=_FakeEstimator(),
                            image_reader=lambda _path: np.zeros((SIZE, SIZE, 3), np.uint8))
    for folder in ("depth_prior", "depth_normals"):
        assert np.load(dense / folder / "a.png.npy").shape[:2] == (SIZE, SIZE)
    assert {path: path.read_bytes() for path in linked} == linked
