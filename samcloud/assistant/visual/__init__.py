# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Visual helpers of the AI assistant (privacy blur for every image that leaves the project towards a model)."""

from __future__ import annotations

from samcloud.assistant.visual.privacy_masks import (
    DEFAULT_PROMPTS,
    MASK_NONE,
    MASK_PERSON,
    MASK_SCREEN,
    PRIVACY_VERSION,
    STATUS_MISSING,
    STATUS_OK,
    WITHHELD_NOTE,
    apply_privacy,
    build_privacy_masks,
    cache_dir,
    ensure_privacy_masks,
    gpu_ready,
    image_path,
    mask_for_image,
    privacy_image,
    prompt_groups,
)

__all__ = [
    "DEFAULT_PROMPTS",
    "MASK_NONE",
    "MASK_PERSON",
    "MASK_SCREEN",
    "PRIVACY_VERSION",
    "STATUS_MISSING",
    "STATUS_OK",
    "WITHHELD_NOTE",
    "apply_privacy",
    "build_privacy_masks",
    "cache_dir",
    "ensure_privacy_masks",
    "gpu_ready",
    "image_path",
    "mask_for_image",
    "privacy_image",
    "prompt_groups",
]
