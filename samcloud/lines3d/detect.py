# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""2D line segment detectors (pluggable).

``opencv_lsd``: OpenCV's ``createLineSegmentDetector`` (Apache-2.0, present again since OpenCV 4.5.4); no extra
dependency, always available.

``deeplsd``: DeepLSD (MIT code) with the MegaDepth weights ``deeplsd_md.tar`` (MIT) and the compiled pytlsd module
(AGPL-3.0-or-later LSD core, compatible with SAMcloud). Used only when the ``deeplsd`` package and ``pytlsd`` import
and the configured weights file exists; nothing is ever downloaded. The wireframe weights are refused.

Segments are float32 arrays (n, 4) = x1, y1, x2, y2 in pixels of the full-resolution undistorted image.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class Detector(Protocol):
    name: str

    def detect(self, gray: np.ndarray) -> np.ndarray: ...

    def key(self) -> str: ...


def _empty() -> np.ndarray:
    return np.zeros((0, 4), dtype=np.float32)


class OpenCvLsd:
    """Classic LSD from OpenCV."""

    name = "opencv_lsd"

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        import cv2

        settings = settings or {}
        refine = {"none": cv2.LSD_REFINE_NONE, "std": cv2.LSD_REFINE_STD, "adv": cv2.LSD_REFINE_ADV}
        self.refine_name = str(settings.get("refine", "std")).lower()
        self.scale = float(settings.get("scale", 0.8))
        if not hasattr(cv2, "createLineSegmentDetector"):
            raise RuntimeError("This OpenCV build has no createLineSegmentDetector (needs OpenCV >= 4.5.4)")
        self._lsd = cv2.createLineSegmentDetector(refine.get(self.refine_name, cv2.LSD_REFINE_STD), self.scale)

    def detect(self, gray: np.ndarray) -> np.ndarray:
        lines = self._lsd.detect(np.ascontiguousarray(gray, dtype=np.uint8))[0]
        return _empty() if lines is None else lines.reshape(-1, 4).astype(np.float32)

    def key(self) -> str:
        return f"opencv_lsd_{self.refine_name}_{self.scale:g}"


# The only DeepLSD checkpoint SAMcloud accepts: deeplsd_md.tar (MegaDepth, MIT), 102 898 193 bytes.
DEEPLSD_MD_SHA256 = "56e9bae263977caa289ae49802987a67d4f00f376ae7e542176c8ae0a6cc2083"
DEEPLSD_MD_SIZE = 102_898_193


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_deeplsd_weights(path: Path, expected_sha256: str | None = DEEPLSD_MD_SHA256) -> None:
    """Refuse anything but the configured checkpoint (default: the published ``deeplsd_md.tar``): checked by size
    and SHA-256, not by file name, so a renamed wireframe checkpoint is refused as well. An empty
    ``expected_sha256`` disables the check (own retrained MIT weights)."""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"DeepLSD weights file not found: '{path}' (it is never downloaded)")
    if "wireframe" in path.name.lower():
        raise RuntimeError("The DeepLSD wireframe weights are not allowed (dataset terms unclear); use deeplsd_md.tar")
    if not expected_sha256:
        return
    if expected_sha256.lower() == DEEPLSD_MD_SHA256 and path.stat().st_size != DEEPLSD_MD_SIZE:
        raise RuntimeError(f"{path.name} is not deeplsd_md.tar (size {path.stat().st_size} bytes)")
    actual = file_sha256(path)
    if actual.lower() != expected_sha256.lower():
        raise RuntimeError(f"{path.name} has SHA-256 {actual}, expected {expected_sha256} (deeplsd_md.tar)")


def load_checkpoint(path: Path):
    """``torch.load`` with ``weights_only=True``; the DeepLSD checkpoint also stores its training configuration
    (omegaconf objects), which are allowed explicitly (data containers only, no callables)."""
    import torch

    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - retry with the narrow allow-list below
        pass
    import collections
    import typing

    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.dictconfig import DictConfig
    from omegaconf.listconfig import ListConfig
    from omegaconf.nodes import AnyNode

    allowed = [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, collections.defaultdict, typing.Any, dict, list, int]
    with torch.serialization.safe_globals(allowed):
        return torch.load(str(path), map_location="cpu", weights_only=True)


class DeepLsd:
    """DeepLSD inference (distance and angle fields, then LSD) with the MegaDepth weights."""

    name = "deeplsd"

    def __init__(self, settings: dict[str, Any], device: str = "cpu") -> None:
        if not str(settings.get("weights") or ""):
            raise RuntimeError("No DeepLSD weights configured (detector.deeplsd.weights; never downloaded)")
        weights = Path(str(settings.get("weights")))
        check_deeplsd_weights(weights, settings.get("sha256", DEEPLSD_MD_SHA256))
        for extra in settings.get("python_paths") or []:
            if extra and str(extra) not in sys.path:
                sys.path.append(str(extra))
        import torch
        import pytlsd  # noqa: F401 - DeepLSD calls it; fail early when missing
        from deeplsd.models.deeplsd_inference import DeepLSD as _DeepLSD

        self.params = dict(settings.get("params") or {})
        self.device = torch.device(device)
        checkpoint = load_checkpoint(weights)
        net = _DeepLSD({"detect_lines": True, "multiscale": False, "line_detection_params": self.params})
        net.load_state_dict(checkpoint["model"])
        self._net = net.to(self.device).eval()
        self._torch = torch
        self.weights_name = weights.name
        self.weights_size = weights.stat().st_size

    def detect(self, gray: np.ndarray) -> np.ndarray:
        torch = self._torch
        tensor = torch.tensor(np.ascontiguousarray(gray), dtype=torch.float, device=self.device)[None, None] / 255.0
        with torch.no_grad():
            out = self._net({"image": tensor})
        lines = np.asarray(out["lines"][0], dtype=np.float32)
        return _empty() if lines.size == 0 else lines.reshape(-1, 4)

    def key(self) -> str:
        digest = hashlib.sha1(json.dumps(self.params, sort_keys=True).encode()).hexdigest()[:8]
        return f"deeplsd_{self.weights_name.split('.')[0]}_{self.weights_size}_{digest}"


def resolve_device(requested: str | None) -> str:
    requested = str(requested or "auto").lower()
    if requested in ("cpu", "cuda"):
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001 - torch missing or broken: CPU
        return "cpu"


def make_detector(settings: dict[str, Any], device: str | None = None) -> tuple[Detector, list[str]]:
    """The configured detector plus notes; ``deeplsd``/``auto`` fall back to ``opencv_lsd`` when DeepLSD, pytlsd or
    the weights are missing (the note says why)."""
    name = str(settings.get("name", "auto")).lower()
    notes: list[str] = []
    if name not in ("auto", "opencv_lsd", "deeplsd"):
        raise ValueError(f"Unknown line detector '{name}' (auto, opencv_lsd, deeplsd)")
    if name in ("auto", "deeplsd"):
        try:
            return DeepLsd(dict(settings.get("deeplsd") or {}), resolve_device(device or settings.get("device"))), notes
        except Exception as error:  # noqa: BLE001 - any import/weights problem means fallback
            notes.append(f"deeplsd unavailable ({type(error).__name__}: {error}); using opencv_lsd")
    return OpenCvLsd(dict(settings.get("opencv_lsd") or {})), notes


def filter_segments(segments: np.ndarray, min_length: float, max_count: int) -> np.ndarray:
    """Segments at least ``min_length`` px long, the longest ``max_count`` (0 = all)."""
    segments = np.asarray(segments, dtype=np.float32).reshape(-1, 4)
    length = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
    keep = np.isfinite(length) & (length >= min_length)
    segments, length = segments[keep], length[keep]
    if max_count and len(segments) > max_count:
        order = np.argsort(-length, kind="stable")[:max_count]
        segments = segments[np.sort(order)]
    return segments


def merge_collinear_2d(segments: np.ndarray, max_angle_deg: float, max_perp_px: float, max_gap_px: float) -> np.ndarray:
    """Join collinear fragments of one image edge.

    Candidate pairs are segments with end points within ``max_gap_px`` of each other (k-d tree); they join when
    their directions differ by at most ``max_angle_deg`` and the end points of each lie within ``max_perp_px`` of
    the other's line. Joined groups (connected components) become the extent of all their end points on their
    total-least-squares line; a group whose end points stray more than 1.5 * ``max_perp_px`` from that line (a
    curved edge) keeps its original pieces.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    segs = np.asarray(segments, dtype=np.float64).reshape(-1, 4)
    n = len(segs)
    if n < 2:
        return segs.astype(np.float32)
    ends = segs.reshape(-1, 2)
    pairs = cKDTree(ends).query_pairs(max_gap_px, output_type="ndarray")
    if not len(pairs):
        return segs.astype(np.float32)
    a, b = pairs[:, 0] // 2, pairs[:, 1] // 2
    keep = a != b
    a, b = a[keep], b[keep]
    d = segs[:, 2:4] - segs[:, 0:2]
    length = np.linalg.norm(d, axis=1)
    u = d / np.maximum(length, 1e-9)[:, None]
    normal = np.stack([-u[:, 1], u[:, 0]], axis=1)
    ok = np.abs(np.sum(u[a] * u[b], axis=1)) >= math.cos(math.radians(max_angle_deg))

    def perp(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        rel = segs[j].reshape(-1, 2, 2) - segs[i, None, 0:2]
        return np.max(np.abs(np.einsum("nkc,nc->nk", rel, normal[i])), axis=1)

    ok &= (perp(a, b) <= max_perp_px) & (perp(b, a) <= max_perp_px)
    a, b = a[ok], b[ok]
    if not len(a):
        return segs.astype(np.float32)
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=count)
    out = [segs[sizes[labels] == 1]]
    order = np.argsort(labels, kind="stable")
    bounds = np.searchsorted(labels[order], np.arange(count + 1))
    for group in np.nonzero(sizes > 1)[0]:
        members = order[bounds[group]:bounds[group + 1]]
        points = segs[members].reshape(-1, 2)
        weights = np.repeat(length[members], 2)
        centre = np.average(points, axis=0, weights=weights)
        centred = (points - centre) * np.sqrt(weights)[:, None]
        axis = np.linalg.svd(centred, full_matrices=False)[2][0]
        offsets = (points - centre) @ np.array([-axis[1], axis[0]])
        if np.max(np.abs(offsets)) > 1.5 * max_perp_px:
            out.append(segs[members])
            continue
        proj = (points - centre) @ axis
        out.append(np.concatenate([centre + proj.min() * axis, centre + proj.max() * axis])[None])
    return np.vstack(out).astype(np.float32)


def detect_image(detector: Detector, gray: np.ndarray, settings: dict[str, Any]) -> np.ndarray:
    """Detect, rescale to full resolution, merge collinear fragments and filter by length and count."""
    import cv2

    max_side = int(settings.get("max_side_px", 0) or 0)
    factor = 1.0
    image = gray
    if max_side and max(gray.shape) > max_side:
        factor = max(gray.shape) / float(max_side)
        image = cv2.resize(gray, (int(round(gray.shape[1] / factor)), int(round(gray.shape[0] / factor))),
                           interpolation=cv2.INTER_AREA)
    segments = detector.detect(image).astype(np.float64)
    if factor != 1.0 and len(segments):
        segments = (segments + 0.5) * factor - 0.5
    min_length = max(float(settings.get("min_length_px", 20.0)),
                     float(settings.get("min_length_rel", 0.0) or 0.0) * float(np.hypot(*gray.shape[:2])))
    segments = filter_segments(segments, 0.5 * min_length, 0)
    merge = dict(settings.get("merge_2d") or {})
    if merge.get("enabled", True) and len(segments) > 1:
        segments = merge_collinear_2d(segments, float(merge.get("max_angle_deg", 1.5)), float(merge.get("max_perp_px", 1.2)),
                                      float(merge.get("max_gap_px", 8.0)))
    return filter_segments(segments, min_length, int(settings.get("max_segments_per_image", 0) or 0))
