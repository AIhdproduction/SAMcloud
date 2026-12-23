# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Object masks on a rendered view with SAMcloud's own SAM3 (never TRELLIS' background removal).

One SAM3 pass per render with three prompt groups: the object's label, person / face, screens.  The object mask is
the union of the label's SAM components that overlap the object's projected points (the instance), else the cleaned
point splat.  Person pixels on the object mean the camera operator stands in front of it: that view is not used.
These labels only find the object.  What is private comes from the project's privacy masks (``views.PrivateSource``) and
always wins over the object.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from samcloud.assistant.visual.privacy_masks import MASK_PERSON, MASK_PLATE, SCREEN_PROMPTS, privacy_regions

PERSON_PROMPTS = ("person", "face")
MIN_OVERLAP = 0.3  # share of a SAM component that must lie on the projected object points


def point_mask(shape: tuple[int, int], uv: np.ndarray, radius: int) -> np.ndarray:
    import cv2

    mask = np.zeros(shape, np.uint8)
    for u, v in np.asarray(uv, float).astype(int):
        if 0 <= u < shape[1] and 0 <= v < shape[0]:
            cv2.circle(mask, (int(u), int(v)), int(radius), 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask > 0


class SamMasker:
    """Lazy SAM3 labeler (loads on first use; needs CUDA)."""

    def __init__(self) -> None:
        self._labelers: dict[str, Any] = {}

    def _labeler(self, label: str, size: int) -> Any:
        key = f"{label}|{size}"
        if key not in self._labelers:
            from samcloud.engine.sam_labeler import SemanticLabeler

            self._labelers[key] = SemanticLabeler(["object", "person", "screen"],
                                                  prompts=[[label], list(PERSON_PROMPTS), list(SCREEN_PROMPTS)],
                                                  tile_size=size)
        return self._labelers[key]

    def __call__(self, image_bgr: np.ndarray, label: str) -> np.ndarray:
        import cv2

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        labels, _ = self._labeler(label, max(image_bgr.shape[:2])).label_image_scores(rgb)
        return labels

    def release(self) -> None:
        self._labelers.clear()
        try:
            from samcloud.core.gpu_memory import release_cuda_memory

            release_cuda_memory()
        except Exception:  # noqa: BLE001 - best effort
            pass


def object_mask(labels: np.ndarray, points: np.ndarray, private: np.ndarray, *, is_screen: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    """(object mask, info) from the SAM raster (1 object, 2 person, 3 screen), the projected point mask and the
    privacy raster ``private`` of the same view: its persons and plates (already widened there) are never part of the
    object, nor is the widened person of the SAM raster."""
    import cv2

    info: dict[str, Any] = {}
    person = (labels == 2) | (private == MASK_PERSON)
    hidden = person | (private == MASK_PLATE)
    for region in privacy_regions(np.where(labels == 2, MASK_PERSON, 0)).values():
        hidden |= region > 0
    sam = ((labels == 1) | ((labels == 3) & is_screen)) & ~hidden
    count, components = cv2.connectedComponents(sam.astype(np.uint8))
    keep = np.zeros_like(sam)
    for index in range(1, count):
        part = components == index
        overlap = float((part & points).sum()) / max(int(part.sum()), 1)
        if overlap >= MIN_OVERLAP:
            keep |= part
    info["person_on_object"] = round(float((person & points).sum()) / max(int(points.sum()), 1), 3)
    if keep.sum() >= 0.25 * points.sum():
        info["source"] = "sam"
        info["sam_vs_points_iou"] = round(float((keep & points).sum()) / max(int((keep | points).sum()), 1), 3)
        return keep, info
    info["source"] = "points"
    return points & ~hidden, info


def rgba_crop(image_bgr: np.ndarray, mask: np.ndarray, pad: float = 0.12) -> np.ndarray:
    """Square RGBA crop with the mask as alpha (real alpha: TRELLIS never runs its own background removal)."""
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * pad)) + 2
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    out = np.zeros((side, side, 4), np.uint8)
    rgba = np.dstack([image_bgr[..., ::-1], (mask > 0).astype(np.uint8) * 255])
    sx0, sy0 = cx - side // 2, cy - side // 2
    ax0, ay0 = max(sx0, 0), max(sy0, 0)
    ax1, ay1 = min(sx0 + side, image_bgr.shape[1]), min(sy0 + side, image_bgr.shape[0])
    out[ay0 - sy0:ay1 - sy0, ax0 - sx0:ax1 - sx0] = rgba[ay0:ay1, ax0:ax1]
    out[..., :3][out[..., 3] == 0] = 0
    out[0, 0, 3] = 0  # always some transparency: the TRELLIS script asserts real alpha
    return out
