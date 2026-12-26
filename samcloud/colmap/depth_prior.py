# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Monocular depth priors aligned to the COLMAP reconstruction (indoor).

COLMAP measures depth only where there is texture; white walls, ceilings and
floors stay empty. A monocular depth model predicts a dense depth for every
pixel of a photo, but in its own, slightly wrong scale. Each prediction is
therefore aligned per view to COLMAP's own filtered (geometric) depth map with a
robust linear fit ``colmap ~= scale * prior + shift`` on the pixels both
measured. A view whose fit does not agree with COLMAP within ``max_fit_error``
is not used at all.

The aligned depth maps are cached as float16 ``.npy`` files at depth-map
resolution in ``dense/depth_prior/`` and read by the point cleaning and the
plane fill. They are temporary and removed with the other dense caches.
Optional surface normals (only for providers that support them) are cached as
float16 ``dense/depth_normals/<view>.npy`` when ``depth_prior.normals`` is true.

The default is MoGe-2 ViT-L Normal (MIT); V2 Small (Apache-2.0) is the light alternative.
Depth-Anything V2 Large (CC-BY-NC-4.0) runs only when non-commercial use is chosen, never as a fallback.

Nothing is downloaded or installed by SAMcloud. A missing weight folder or
package raises a clear ``FileNotFoundError`` and the pipeline turns it into its
existing fallback (step 6 continues without priors).

Model code: https://github.com/DepthAnything/Depth-Anything-V2 (Apache-2.0).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from samcloud.colmap.plane_fill import View, read_colmap_array
from samcloud.core.images import read_stored
from samcloud.core.paths import MODELS_DIRECTORY, PROJECT_ROOT

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "small": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "large": {
        "encoder": "vitl",
        "features": 256,
        "out_channels": [256, 512, 1024, 1024],
    },
}
CODE_DIRECTORY = PROJECT_ROOT / "third_party" / "Depth-Anything-V2" / "metric_depth"
WEIGHTS_DIRECTORY = MODELS_DIRECTORY / "depth_anything_v2"

MOGE2_REPO = "moge-2-vitl-normal"
MOGE2_WEIGHTS_DIRECTORY = MODELS_DIRECTORY / "moge2"

PROVIDERS = ("depth_anything_v2", "moge2")
DEPTH_USAGES = ("non_commercial", "commercial")
PROJECT_MODELS = ("large", "small", "moge2", "off")

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "usage": "commercial",
    "commercial_model": "moge2",
    "normals": False,
    "input_size": 518,
    "max_depth": 20.0,
    "min_fit_pixels": 2000,
    "fit_inlier_error": 0.05,
    "max_fit_error": 0.06,
    # MoGe-2 only: hand the known camera field of view to the model instead of letting it guess the focal
    # length (it guessed fx 790-956 px instead of 626 px on 90-degree cubemap faces, test_home 2026-12-05).
    "moge2_known_fov": True,
    # MoGe-2 only: a view without its own fit gets the median fit of the other views only when it has at
    # least this many COLMAP pixels to check it against (MoGe-2's metric scale varies per image: 0.55-1.17
    # among well-aligned views). Depth-Anything keeps the old check (< 50 pixels = accepted unchecked).
    "moge2_global_check_min_pixels": 500,
    # Providers with several candidates per view (MoGe-2): largest relative distance to the nearest other good one.
    "candidate_agreement": 0.1,
}

# MoGe-2 is asked with these numbers of image tokens. Its own default for large images (3600) makes one side of many
# 90-degree cube faces with plain walls collapse: 351 of 1839 views of test_home had no usable depth (2026-12-26).
MOGE2_TOKENS = (1200, 400)


def project_depth_model(value: str | None) -> str:
    """Read project files written with earlier model choices."""
    if value is None or value == "auto" or value in PROJECT_MODELS:
        return value or "auto"
    warnings.warn(f"Unsupported depth model '{value}'. Using the depth usage settings.", stacklevel=2)
    return "auto"


def resolve_depth_model(
    config: dict[str, Any], depth_usage: str | None = None, depth_model: str | None = None,
) -> tuple[str, str] | None:
    """Resolve a project or CLI choice against the global usage settings."""
    if "provider" in config or "model" in config:
        warnings.warn(
            f"Legacy depth prior provider/model ({config.get('provider')}/{config.get('model')}). "
            "Using usage and commercial_model instead.", stacklevel=2,
        )
    model = project_depth_model(depth_model)
    if model == "off":
        return None
    usage = depth_usage or config.get("usage", DEFAULTS["usage"])
    if depth_usage is None and model != "auto":
        # Projects saved before usage was introduced only record their model.
        usage = "non_commercial" if model == "large" else "commercial"
    if usage == "non_commercial":
        return "depth_anything_v2", "large"
    if usage != "commercial":
        raise ValueError(f"Unknown depth usage '{usage}'. Choose non_commercial or commercial.")
    if model == "large":
        warnings.warn("V2 Large is non-commercial. Using the configured commercial model.", stacklevel=2)
    commercial = config.get("commercial_model", DEFAULTS["commercial_model"])
    if model in ("small", "moge2"):
        commercial = "v2_small" if model == "small" else "moge2"
    if commercial == "v2_small":
        return "depth_anything_v2", "small"
    if commercial != "moge2":
        warnings.warn(f"Unknown commercial depth model '{commercial}'. Using MoGe-2.", stacklevel=2)
    return "moge2", "large"


def weights_path(model: str) -> Path:
    encoder = MODEL_CONFIGS[model]["encoder"]
    return WEIGHTS_DIRECTORY / f"depth_anything_v2_metric_hypersim_{encoder}.pth"


def _to_numpy(value: Any) -> np.ndarray:
    """Float32 numpy copy of a model output (a CUDA/CPU torch tensor or an array-like)."""
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _safe_torch_load(path: Path, *, torch_module: Any | None = None) -> Any:
    """Load a checkpoint with ``weights_only=True``.

    Refuse an old PyTorch without that keyword with a clear error instead of
    silently falling back to unrestricted unpickling.
    """
    import torch

    module = torch_module or torch
    try:
        return module.load(str(path), map_location="cpu", weights_only=True)
    except TypeError as error:
        if "weights_only" not in str(error):
            raise
        raise RuntimeError(
            f"Safe checkpoint loading needs torch.load(weights_only=True), but this "
            f"PyTorch version ({getattr(module, '__version__', 'unknown')}) does not "
            f"support it; upgrade PyTorch to load {path}."
        ) from error


def moge2_directory(model: str) -> Path:
    """Local MoGe-2 folder: primary ``models/moge2/vitl-normal``, legacy ``moge-2-vitl-normal``."""
    candidates = [
        MOGE2_WEIGHTS_DIRECTORY / MOGE2_REPO.removeprefix("moge-2-"),
        MOGE2_WEIGHTS_DIRECTORY / MOGE2_REPO,
        MOGE2_WEIGHTS_DIRECTORY / str(model),
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return MOGE2_WEIGHTS_DIRECTORY / MOGE2_REPO.removeprefix("moge-2-")


def moge2_checkpoint(model: str) -> Path:
    """The local MoGe-2 checkpoint file (never a folder)."""
    directory = moge2_directory(model)
    for name in ("model.pt", "model.pth", "model.safetensors", "model.bin"):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return directory / "model.pt"


def _moge2_default_config(model: str) -> dict[str, Any]:
    """Build the ViT-L configuration for a bare state dict."""
    if model != "large":
        raise ValueError(f"Unknown MoGe-2 model '{model}'. Use large (ViT-L Normal).")
    encoder = {"backbone": "dinov2_vitl14", "intermediate_layers": [5, 11, 17, 23], "dim_out": 1024}
    dim = encoder["dim_out"]
    stage_dims = [dim, 256, 128, 64, 32]

    def head(out_channels: int) -> dict[str, Any]:
        return {
            "dim_in": list(stage_dims),
            "dim_out": [None, None, None, None, out_channels],
            "dim_res_blocks": list(stage_dims),
            "num_res_blocks": [0, 1, 1, 1, 0],
            "res_block_in_norm": "none",
            "res_block_hidden_norm": "none",
            "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"],
        }

    return {
        "encoder": dict(encoder),
        "neck": {
            "dim_in": [dim + 2, 2, 2, 2, 2],
            "dim_out": None,
            "dim_res_blocks": list(stage_dims),
            "num_res_blocks": [0, 2, 2, 2, 0],
            "res_block_in_norm": "none",
            "res_block_hidden_norm": "none",
            "resamplers": ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"],
        },
        "points_head": head(3),
        "normal_head": head(3),
        "mask_head": head(1),
        "scale_head": {"dims": [dim, dim, dim, 1]},
        "remap_output": "exp",
        "num_tokens_range": [1200, 3600],
    }


def _moge2_checkpoint_parts(checkpoint: Any, model: str) -> tuple[dict[str, Any], Any]:
    """Return ``(model_config, state_dict)`` from the official wrapper or a bare state dict."""
    import torch

    if isinstance(checkpoint, dict) and "model" in checkpoint:
        config = checkpoint.get("model_config")
        state = checkpoint["model"]
        if not isinstance(config, dict) or not isinstance(state, dict):
            raise RuntimeError(
                "MoGe-2 checkpoint has 'model' but no usable 'model_config'/'model' mapping"
            )
        return config, state
    if isinstance(checkpoint, dict) and checkpoint and all(
        torch.is_tensor(value) for value in checkpoint.values()
    ):
        return _moge2_default_config(model), checkpoint
    raise RuntimeError(
        "Unrecognised MoGe-2 checkpoint structure; expected a dict with 'model_config' and "
        "'model', or a bare state dict of tensors"
    )


def _depth_anything_v2_availability(model: str) -> str | None:
    if not (CODE_DIRECTORY / "depth_anything_v2" / "dpt.py").is_file():
        return f"Depth-Anything-V2 code missing in {CODE_DIRECTORY}"
    if not weights_path(model).is_file():
        return f"Depth-Anything-V2 weights missing: {weights_path(model)}"
    return None


def availability(
    model_or_settings: Any = "large", provider: str | None = None
) -> str | None:
    """Return None when code and weights are present, otherwise a short reason.

    Accepts either a settings mapping (``provider``/``model`` keys) or the historic
    ``availability(model)`` call for Depth-Anything-V2.
    """
    settings = model_or_settings if isinstance(model_or_settings, dict) else {
        "provider": provider or "depth_anything_v2", "model": model_or_settings,
    }
    try:
        provider_name, model, _ = validate_settings(settings)
    except ValueError as error:
        return str(error)
    if provider_name == "depth_anything_v2":
        return _depth_anything_v2_availability(model)
    checkpoint = moge2_checkpoint(model)
    if not checkpoint.is_file():
        return (
            f"MoGe-2 weights missing: {moge2_directory(model)}/model.pt "
            f"(run setup.bat, or download model.pt of the Hugging Face repo Ruicheng/{MOGE2_REPO})"
        )
    if importlib.util.find_spec("moge") is None:
        return (
            "MoGe-2 python package 'moge' is not installed "
            "(pip install --no-deps -r requirements-moge.txt)"
        )
    return None


def validate_settings(settings: dict[str, Any]) -> tuple[str, str, bool]:
    """Return ``(provider, model, normals)`` and raise ``ValueError`` for an unsupported choice."""
    if "provider" in settings or "model" in settings:
        provider = str(settings.get("provider", "depth_anything_v2")).lower()
        model = str(settings.get("model", "large")).lower()
    else:
        provider, model = resolve_depth_model(settings)
    if provider not in PROVIDERS:
        raise ValueError(f"unknown depth provider '{provider}' (use {', '.join(PROVIDERS)})")
    if provider == "depth_anything_v2" and model not in MODEL_CONFIGS:
        raise ValueError(f"unknown Depth-Anything-V2 model '{model}' (use small or large)")
    if provider == "moge2" and model != "large":
        raise ValueError(f"unknown MoGe-2 model '{model}' (use large for ViT-L Normal)")
    return provider, model, bool(settings.get("normals", False))


class DepthProvider(Protocol):
    """Minimal interface used by :func:`compute_depth_priors`."""

    model: str
    supports_normals: bool

    def predict(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return an HxW float32 depth map (metres in the model's scale)."""
        raise NotImplementedError

    def predict_normals(self, image_bgr: np.ndarray) -> np.ndarray | None:
        """Return an HxWx3 float32 normal map, or None when the provider has no normal head."""
        raise NotImplementedError


class DepthAnythingEstimator:
    """Metric indoor Depth-Anything-V2 on the GPU (falls back to CPU)."""

    provider = "depth_anything_v2"
    supports_normals = False

    def __init__(
        self, model: str = "large", *, input_size: int = 518, max_depth: float = 20.0
    ) -> None:
        import torch

        reason = availability(model)
        if reason:
            raise FileNotFoundError(reason)
        if str(CODE_DIRECTORY) not in sys.path:
            sys.path.insert(0, str(CODE_DIRECTORY))
        from depth_anything_v2.dpt import DepthAnythingV2

        self.model = str(model)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.input_size = int(input_size)
        network = DepthAnythingV2(
            **{**MODEL_CONFIGS[model], "max_depth": float(max_depth)}
        )
        network.load_state_dict(_safe_torch_load(weights_path(model)))
        self.network = network.to(self.device).eval()

    def predict(self, image_bgr: np.ndarray) -> np.ndarray:
        """Return an HxW float32 depth map (metres in the model's scale)."""
        return np.asarray(
            self.network.infer_image(image_bgr, self.input_size), dtype=np.float32
        )

    def predict_normals(self, image_bgr: np.ndarray) -> np.ndarray | None:
        """Depth-Anything-V2 has no surface-normal head."""
        return None


class MoGe2Provider:
    """MoGe-2 adapter (MIT code and weights), metric depth + surface normals.

    The ViT-L Normal checkpoint lives in ``models/moge2/vitl-normal/`` or the
    legacy folder ``models/moge2/moge-2-vitl-normal/``. Load the local weights
    with ``torch.load(weights_only=True)`` and import ``moge`` on demand.
    """

    provider = "moge2"
    supports_normals = True
    # compute_depth_priors passes ``fov_x`` (degrees) of the view; MoGe-2 then only recovers the depth shift.
    uses_intrinsics = True
    # Its depth carries a validity mask (0 = invalid): alignment and resize keep those pixels invalid.
    has_mask = True

    def __init__(self, model: str = "large", *, device: str | None = None) -> None:
        reason = availability({"provider": self.provider, "model": model})
        if reason:
            raise FileNotFoundError(reason)
        import torch
        from moge.model.v2 import MoGeModel

        self.model = str(model)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint_path = moge2_checkpoint(model)
        checkpoint = _safe_torch_load(checkpoint_path)
        model_config, state_dict = _moge2_checkpoint_parts(checkpoint, model)
        try:
            network = MoGeModel(**model_config)
            missing, unexpected = network.load_state_dict(state_dict, strict=False)
        except Exception as error:  # noqa: BLE001 - the caller falls back to no prior
            raise RuntimeError(
                f"MoGe-2 checkpoint {checkpoint_path} could not be loaded: {error}"
            ) from error
        if missing:
            warnings.warn(
                f"MoGe-2 checkpoint is missing {len(missing)} parameter(s): {missing}"
            )
        if unexpected:
            warnings.warn(
                f"MoGe-2 checkpoint has {len(unexpected)} unexpected parameter(s): {unexpected}"
            )
        self.network = network.to(self.device).eval()
        self._last_key: int | None = None
        self._last_output: dict[str, Any] | None = None

    def _infer(
        self, image_bgr: np.ndarray, fov_x: float | None = None, num_tokens: int = MOGE2_TOKENS[0],
    ) -> dict[str, Any]:
        import torch

        image = np.asarray(image_bgr)[..., ::-1]  # OpenCV BGR -> model RGB
        tensor = torch.tensor(
            image / 255.0, dtype=torch.float32, device=self.device
        ).permute(2, 0, 1)
        # half precision fails on the CPU ("Input type (c10::Half) and bias type (float)")
        kwargs: dict[str, Any] = {"num_tokens": num_tokens, "use_fp16": str(self.device).startswith("cuda")}
        if fov_x is not None:
            kwargs["fov_x"] = float(fov_x)
        with torch.no_grad():
            output = self.network.infer(tensor, **kwargs)
        self._last_key = (id(image_bgr), fov_x)
        self._last_output = output
        return output

    def predict(self, image_bgr: np.ndarray, fov_x: float | None = None) -> np.ndarray:
        """Return an HxW float32 metric depth map; 0 where MoGe-2's own validity mask rejects the pixel.

        ``fov_x``: known horizontal field of view in degrees (else MoGe-2 estimates the focal length).
        """
        return self._masked_depth(self._infer(image_bgr, fov_x))

    def predict_candidates(self, image_bgr: np.ndarray, fov_x: float | None = None) -> list[np.ndarray]:
        """Several depth maps of one image: each token count, as taken and mirrored left-right (see MOGE2_TOKENS)."""
        mirrored = np.ascontiguousarray(np.asarray(image_bgr)[:, ::-1])
        found = []
        for tokens in MOGE2_TOKENS:
            found.append(self._masked_depth(self._infer(image_bgr, fov_x, tokens)))
            found.append(self._masked_depth(self._infer(mirrored, fov_x, tokens))[:, ::-1])
        self._last_key = None  # the normals are asked for the image as taken
        return found

    @staticmethod
    def _masked_depth(output: dict[str, Any]) -> np.ndarray:
        depth = _to_numpy(output["depth"])
        valid = np.isfinite(depth) & (depth > 0)
        mask = output.get("mask") if isinstance(output, dict) else None
        if mask is not None:
            mask = np.asarray(_to_numpy(mask), dtype=bool)
            if mask.shape == depth.shape:
                valid &= mask
        return np.where(valid, depth, 0.0).astype(np.float32, copy=False)

    def predict_normals(self, image_bgr: np.ndarray, fov_x: float | None = None) -> np.ndarray | None:
        """Return an HxWx3 float32 normal map in OpenCV camera coordinates."""
        if self._last_key == (id(image_bgr), fov_x) and self._last_output is not None:
            output = self._last_output
        else:
            output = self._infer(image_bgr, fov_x)
        normal = output.get("normal") if isinstance(output, dict) else None
        if normal is None:
            return None
        normal = _to_numpy(normal)
        return np.where(np.isfinite(normal), normal, 0.0).astype(np.float32, copy=False)


def create_estimator(settings: dict[str, Any]) -> DepthProvider:
    """Build the configured provider; raises when weights/package are missing."""
    provider, model, _ = validate_settings(settings)
    if provider == "depth_anything_v2":
        return DepthAnythingEstimator(
            model,
            input_size=int(settings.get("input_size", 518)),
            max_depth=float(settings.get("max_depth", 20.0)),
        )
    return MoGe2Provider(model)


def prior_cache_matches(dense_dir: Path, settings: dict[str, Any]) -> bool:
    """True when the cached prior report and files belong to provider+model+normals.

    Old caches without the provider key never match, so a provider change can
    never silently reuse priors of another model.
    """
    dense_dir = Path(dense_dir)
    prior_dir = dense_dir / "depth_prior"
    if not (prior_dir.is_dir() and any(prior_dir.rglob("*.npy"))):
        return False
    try:
        report = json.loads(
            (dense_dir / "depth_prior.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return False
    if not isinstance(report, dict) or report.get("incomplete"):
        return False
    try:
        provider, model, want_normals = validate_settings(settings)
    except ValueError:
        return False
    if str(report.get("provider", "")).lower() != provider:
        return False
    if str(report.get("model", "")).lower() != model:
        return False
    if provider == "moge2" and report.get("tokens") != list(MOGE2_TOKENS):
        return False  # priors made with 3600 tokens miss many views with plain walls
    reported_requested = bool(
        report.get("normals_requested", report.get("normals", False))
    )
    if reported_requested != want_normals:
        return False
    if bool(report.get("normals", False)):
        normals_dir = dense_dir / "depth_normals"
        if not (normals_dir.is_dir() and any(normals_dir.rglob("*.npy"))):
            return False
    return True


def align_to_colmap(
    prediction: np.ndarray,
    colmap_depth: np.ndarray,
    settings: dict[str, Any],
    *,
    masked: bool = False,
) -> tuple[np.ndarray | None, dict[str, float]]:
    """Fit ``colmap ~= scale * prediction + shift`` robustly; None when it does not fit.

    ``masked`` (providers with their own validity mask, MoGe-2): pixels with ``prediction <= 0`` stay
    invalid (0) in the aligned map instead of becoming ``shift``, and the resize does not blend them.
    Without it (Depth-Anything) the original behaviour is kept bit for bit.
    """
    prediction = _resize_prediction(prediction, colmap_depth.shape[:2], masked=masked)
    valid = (colmap_depth > 0) & (prediction > 0)
    info: dict[str, float] = {"pixels": float(np.count_nonzero(valid))}
    if info["pixels"] < int(settings["min_fit_pixels"]):
        return None, info
    target = colmap_depth[valid].astype(np.float64)
    source = prediction[valid].astype(np.float64)
    scale, shift = float(np.median(target / source)), 0.0
    inliers = np.ones(len(target), dtype=bool)
    for _ in range(4):
        relative = np.abs(scale * source + shift - target) / target
        inliers = relative <= float(settings["fit_inlier_error"]) * 2
        if np.count_nonzero(inliers) < int(settings["min_fit_pixels"]) // 2:
            return None, info
        design = np.column_stack((source[inliers], np.ones(np.count_nonzero(inliers))))
        scale, shift = (
            float(value)
            for value in np.linalg.lstsq(design, target[inliers], rcond=None)[0]
        )
        if scale <= 0:
            return None, info
    error = float(np.median(np.abs(scale * source + shift - target) / target))
    info.update(
        {
            "scale": scale,
            "shift": shift,
            "median_error": error,
            "inlier_share": float(
                np.mean(
                    np.abs(scale * source + shift - target) / target
                    <= float(settings["fit_inlier_error"])
                )
            ),
        }
    )
    if error > float(settings["max_fit_error"]):
        return None, info
    return _affine(prediction, scale, shift, masked=masked), info


def align_best_candidate(
    predictions: list[np.ndarray], colmap_depth: np.ndarray, settings: dict[str, Any], *, masked: bool = False,
) -> tuple[np.ndarray | None, dict[str, float]]:
    """Fit every candidate to COLMAP, keep the one with the smallest error, drop where the other good ones disagree.

    ``max_fit_error`` stays the limit for every candidate. COLMAP measures little on plain walls and ceilings, so a
    candidate can fit and still be wrong there. A pixel stays only when at least one other candidate (with at most twice
    the best error) confirms it. A single good candidate is used as it is.
    """
    fits = [align_to_colmap(prediction, colmap_depth, settings, masked=masked) for prediction in predictions]
    good = sorted((fit for fit in fits if fit[0] is not None), key=lambda fit: fit[1]["median_error"])
    if not good:
        return fits[0]
    aligned, info = good[0]
    others = [other for other, found in good[1:] if found["median_error"] <= 2 * info["median_error"]]
    if others:
        distance = np.min([np.abs(other - aligned) for other in others], axis=0)
        aligned = np.where(distance < float(settings["candidate_agreement"]) * aligned, aligned, 0.0).astype(np.float32)
    return aligned, info


def _resize_prediction(prediction: np.ndarray, shape: tuple[int, int], *, masked: bool = False) -> np.ndarray:
    """Resize a provider depth map to ``shape`` without inventing depth at invalid pixels.

    A map without invalid pixels (Depth-Anything) is resized bilinearly as before. With invalid
    pixels (0 / non-finite, MoGe-2's mask) a bilinear resize would blend real depth with 0 and create
    "flying" depths along the mask border; there only fully valid neighbourhoods keep a value.
    """
    import cv2

    height, width = shape
    if prediction.shape[:2] == (height, width):
        return prediction
    if not masked:  # original behaviour (Depth-Anything)
        return cv2.resize(prediction, (width, height), interpolation=cv2.INTER_LINEAR)
    prediction = np.asarray(prediction, dtype=np.float32)
    valid = np.isfinite(prediction) & (prediction > 0)
    if valid.all():
        return cv2.resize(prediction, (width, height), interpolation=cv2.INTER_LINEAR)
    weight = cv2.resize(valid.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    total = cv2.resize(
        np.where(valid, prediction, 0.0).astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR
    )
    full = weight >= 0.999
    return np.where(full, total / np.maximum(weight, 1e-6), 0.0).astype(np.float32)


def _affine(prediction: np.ndarray, scale: float, shift: float, *, masked: bool = False) -> np.ndarray:
    """``scale * prediction + shift``; negative results become 0.

    ``masked``: invalid pixels (``prediction <= 0``) become 0 too (else they get ``shift`` as before).
    """
    if masked:
        aligned = np.where(prediction > 0, scale * prediction + shift, 0.0).astype(np.float32)
    else:
        aligned = (scale * prediction + shift).astype(np.float32)
    aligned[aligned <= 0] = 0.0
    return aligned


def view_fov_x(view: View) -> float:
    """Horizontal field of view (degrees) of a pinhole view."""
    return float(np.degrees(2.0 * np.arctan(float(view.width) / (2.0 * float(view.fx)))))


def prior_path(prior_dir: Path, name: str) -> Path:
    return Path(prior_dir) / f"{name}.npy"


def normal_path(normals_dir: Path, name: str) -> Path:
    return Path(normals_dir) / f"{name}.npy"


def _fit_normals(normals: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize a provider normal map to the aligned depth-map resolution."""
    import cv2

    height, width = shape
    normals = np.asarray(normals, dtype=np.float32)
    if normals.shape[:2] != (height, width):
        normals = cv2.resize(normals, (width, height), interpolation=cv2.INTER_LINEAR)
    return normals


def _apply_fit(
    prediction: np.ndarray, shape: tuple[int, int], scale: float, shift: float, *, masked: bool = False
) -> np.ndarray:
    return _affine(_resize_prediction(prediction, shape, masked=masked), scale, shift, masked=masked)


def _global_check(
    aligned: np.ndarray, colmap_depth: np.ndarray, settings: dict[str, Any], min_pixels: int = 0
) -> bool:
    """A view aligned with the global fit must not contradict COLMAP where COLMAP measured.

    ``min_pixels`` > 0: fewer COLMAP pixels than that reject the view (nothing to check it against);
    0 keeps the original rule (fewer than 50 pixels = accepted unchecked).
    """
    valid = (colmap_depth > 0) & (aligned > 0)
    if min_pixels > 0 and np.count_nonzero(valid) < min_pixels:
        return False
    if np.count_nonzero(valid) < 50:
        return True
    error = np.abs(aligned[valid] - colmap_depth[valid]) / colmap_depth[valid]
    return float(np.median(error)) <= 1.5 * float(settings["max_fit_error"])


def compute_depth_priors(
    dense_dir: Path,
    views: list[View],
    settings: dict[str, Any] | None = None,
    *,
    estimator: Any | None = None,
    image_reader: Callable[[Path], np.ndarray | None] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Predict, align and cache one depth prior per dense view.

    Pass 1 fits every view to its own COLMAP depth. Views with too little
    COLMAP depth (typically white walls) get the median fit of all good views
    in pass 2, provided they do not contradict the COLMAP pixels they have.
    When ``settings['normals']`` is true and the provider has a normal head,
    ``dense/depth_normals/<view>.npy`` is written next to the depth cache.

    Before predicting, the cached prior (and normal) file of every view of this run is removed:
    a view this provider cannot align must not keep the prior of an earlier run or another model
    (a MoGe-2 shadow of a Depth-Anything project kept 357 stale Depth-Anything priors, 2026-12-05).
    Providers with ``uses_intrinsics`` (MoGe-2) get the view's horizontal field of view.
    """
    settings = {**DEFAULTS, **(settings or {})}
    dense_dir = Path(dense_dir)
    prior_dir = dense_dir / "depth_prior"
    prior_dir.mkdir(parents=True, exist_ok=True)
    normals_requested = bool(settings.get("normals", False))
    if estimator is None:
        estimator = create_estimator(settings)
    provider = str(
        getattr(estimator, "provider", settings.get("provider", "depth_anything_v2"))
    ).lower()
    model = str(getattr(estimator, "model", settings.get("model", "large")))
    want_normals = normals_requested and bool(
        getattr(estimator, "supports_normals", False)
    )
    normals_dir = dense_dir / "depth_normals"
    reader = image_reader or read_stored
    total = 2 * len(views)
    fits, errors, retry = [], [], []
    skipped = 0
    normals_saved = 0
    stale_removed = 0
    masked = bool(getattr(estimator, "has_mask", False))
    # Abort safety: invalidate the old report before any cache file is removed or rewritten, so that
    # prior_cache_matches never reuses a half-written cache after an interrupted run.
    (dense_dir / "depth_prior.json").write_text(
        json.dumps({"provider": provider, "model": model, "incomplete": True}, indent=2), encoding="utf-8"
    )
    for view in views:
        for stale in (prior_path(prior_dir, view.name), normal_path(normals_dir, view.name)):
            if stale.is_file():
                stale.unlink()
                stale_removed += 1
    known_fov = bool(getattr(estimator, "uses_intrinsics", False)) and bool(
        settings.get(f"{provider}_known_fov", False)
    )
    global_min_pixels = int(settings.get(f"{provider}_global_check_min_pixels", 0) or 0)

    def predict(image: np.ndarray, view: View) -> np.ndarray:
        if known_fov:
            return estimator.predict(image, fov_x=view_fov_x(view))
        return estimator.predict(image)

    def predict_candidates(image: np.ndarray, view: View) -> list[np.ndarray]:
        several = getattr(estimator, "predict_candidates", None)
        if several is None:
            return [predict(image, view)]
        return several(image, fov_x=view_fov_x(view) if known_fov else None)

    def predict_normals(image: np.ndarray, view: View) -> np.ndarray | None:
        if known_fov:
            return estimator.predict_normals(image, fov_x=view_fov_x(view))
        return estimator.predict_normals(image)

    def save(view: View, aligned: np.ndarray) -> None:
        target = prior_path(prior_dir, view.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, aligned.astype(np.float16))

    def save_normals(view: View, normals: np.ndarray) -> None:
        nonlocal normals_saved
        target = normal_path(normals_dir, view.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, np.asarray(normals, dtype=np.float16))
        normals_saved += 1

    for number, view in enumerate(views, start=1):
        geometric = dense_dir / "stereo" / "depth_maps" / f"{view.name}.geometric.bin"
        image = reader(dense_dir / "images" / view.name)
        if image is None or not geometric.is_file():
            skipped += 1
        else:
            aligned, info = align_best_candidate(
                predict_candidates(image, view), read_colmap_array(geometric), settings, masked=masked
            )
            if aligned is None:
                retry.append(view)
            else:
                save(view, aligned)
                if want_normals:
                    normals = predict_normals(image, view)
                    if normals is not None:
                        save_normals(view, _fit_normals(normals, aligned.shape[:2]))
                fits.append((info["scale"], info["shift"]))
                errors.append(info["median_error"])
        if progress is not None:
            progress(number, total)
    global_fit = None
    fallback = 0
    if fits:
        global_fit = (
            float(np.median([fit[0] for fit in fits])),
            float(np.median([fit[1] for fit in fits])),
        )
        for number, view in enumerate(retry, start=len(views) + 1):
            geometric = read_colmap_array(
                dense_dir / "stereo" / "depth_maps" / f"{view.name}.geometric.bin"
            )
            image = reader(dense_dir / "images" / view.name)
            candidates = (
                _apply_fit(prediction, geometric.shape[:2], *global_fit, masked=masked)
                for prediction in predict_candidates(image, view)
            )
            aligned = next((c for c in candidates if _global_check(c, geometric, settings, global_min_pixels)), None)
            if aligned is not None:
                save(view, aligned)
                if want_normals:
                    normals = predict_normals(image, view)
                    if normals is not None:
                        save_normals(view, _fit_normals(normals, geometric.shape[:2]))
                fallback += 1
            else:
                skipped += 1
            if progress is not None:
                progress(number, total)
    else:
        skipped += len(retry)
    if progress is not None:
        progress(total, total)
    report = {
        "provider": provider,
        "model": model,
        "normals": want_normals,
        "normals_requested": normals_requested,
        "normals_views": normals_saved,
        "views": len(views),
        "aligned_views": len(fits),
        "global_fit_views": fallback,
        "skipped_views": skipped,
        "global_fit": global_fit,
        "median_fit_error": round(float(np.median(errors)), 4) if errors else None,
        "known_fov": known_fov,
        "tokens": list(MOGE2_TOKENS) if provider == "moge2" else None,
        "stale_files_removed": stale_removed,
    }
    (dense_dir / "depth_prior.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def prior_reader(dense_dir: Path) -> Callable[[str], np.ndarray | None]:
    """Return name -> aligned prior depth (float32) or None."""
    prior_dir = Path(dense_dir) / "depth_prior"

    def read(name: str) -> np.ndarray | None:
        path = prior_path(prior_dir, name)
        return np.load(path).astype(np.float32) if path.is_file() else None

    return read
