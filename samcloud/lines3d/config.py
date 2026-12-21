# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Settings of the 3D line mapping (``config/lines3d.yml`` plus the optional ``SAMCLOUD_CONFIG_OVERLAY`` section
``lines3d``). Missing keys fall back to the built-in defaults below, so an old or partial file still works."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

CONFIG_NAME = "lines3d.yml"

DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "units_per_metre": "auto",
    "detector": {
        "name": "auto",
        "min_length_px": 20.0,
        "min_length_rel": 0.0,
        "max_side_px": 0,
        "max_segments_per_image": 4000,
        "device": "auto",
        "opencv_lsd": {"refine": "std", "scale": 0.8},
        "deeplsd": {
            "weights": "",
            "sha256": "56e9bae263977caa289ae49802987a67d4f00f376ae7e542176c8ae0a6cc2083",
            "python_paths": [],
            "params": {
                "merge": False,
                "filtering": True,
                "grad_thresh": 3,
                "grad_nfa": True,
            },
        },
        "merge_2d": {
            "enabled": True,
            "max_angle_deg": 1.5,
            "max_perp_px": 1.2,
            "max_gap_px": 8.0,
        },
    },
    "images": {"max_images": 0, "exclude_name_patterns": []},
    "neighbours": {
        "count": 10,
        "min_covisible_points": 10,
        "min_baseline_ratio": 0.03,
        "max_view_angle_deg": 75.0,
    },
    "depth_prior": {
        "source": "auto",
        "margin_low": 0.98,
        "margin_high": 1.02,
        "cloud_margin_low": 0.95,
        "cloud_margin_high": 1.05,
        "global_margin_low": 0.6,
        "global_margin_high": 1.6,
        "cloud_max_points": 8_000_000,
        "zbuffer_scale": 0.25,
    },
    "triangulation": {
        "min_plane_angle_deg": 2.0,
        "min_overlap_ratio": 0.4,
        "min_overlap_px": 10.0,
        "max_candidates_per_view": 6,
        "max_hypotheses_per_segment": 48,
        "max_hypotheses_per_pair": 30000,
    },
    "scoring": {
        "tol_px": 2.0,
        "tol_angle_deg": 3.0,
        "compat_angle_deg": 5.0,
        "compat_dist_m": 0.10,
        "compat_dist_rel_depth": 0.01,
    },
    "refine": {"iterations": 10, "huber_px": 1.0, "max_observations": 96},
    "verify": {
        "min_views": 3,
        "tol_px": 2.0,
        "tol_angle_deg": 3.0,
        "min_extent_support": 2,
        "reassociate": True,
        "min_support_ratio": 0.0,
    },
    "merge": {
        "enabled": True,
        "max_angle_deg": 2.0,
        "max_perp_m": 0.03,
        "max_gap_m": 0.20,
        "min_inlier_share": 0.8,
    },
    "filter": {"min_length_m": 0.05, "max_reproj_px": 2.0, "max_cloud_dist_m": 0.20},
    "cloud": {
        "enabled": True,
        "sample_step_m": 0.05,
        "class_radius_m": 0.15,
        "max_samples_per_line": 400,
        "reach_m": 0.3,
        "max_points": 30_000_000,
    },
    "output": {"write_ply": True, "write_cache": True, "write_observations": True},
    "boundaries": {
        "enabled": False,
        "kinds": ["wall_floor", "wall_ceiling", "jamb", "head", "mullion"],
        "min_mask_share": 0.6,
        "min_length_px": 20,
        "border_margin_px": 8,
    },
}


def merged_with_defaults(data: dict[str, Any] | None) -> dict[str, Any]:
    """``data`` deep-merged over :data:`DEFAULTS` (a missing or empty mapping gives the defaults)."""
    from samcloud.core.configuration import deep_merge

    if data is not None and not isinstance(data, dict):
        raise ValueError("lines3d configuration must be a mapping")
    return deep_merge(copy.deepcopy(DEFAULTS), data or {})


def load_lines3d_config(path: Path | str | None = None) -> dict[str, Any]:
    """The effective settings: ``path`` when given (e.g. the pipeline's merged overlay copy), otherwise
    ``config/lines3d.yml`` with the optional overlay. A missing file gives the disabled defaults."""
    from samcloud.core.configuration import (
        CONFIG_DIRECTORY,
        apply_config_overlay,
        load_yaml,
    )

    if path is not None:
        source = Path(path)
        return merged_with_defaults(load_yaml(source) if source.is_file() else {})
    source = CONFIG_DIRECTORY / CONFIG_NAME
    data = load_yaml(source) if source.is_file() else {}
    return merged_with_defaults(apply_config_overlay(CONFIG_NAME, data))
