# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Bench settings: the ``config/bench.yml`` switches of the benchmark harness.

The file ships with every switch off so a normal run stays byte-identical.  :func:`load_bench_settings` deep-merges
the file (plus the optional ``SAMCLOUD_CONFIG_OVERLAY`` section) over :data:`DEFAULTS`, and never raises: a missing
or broken file falls back to the defaults.  :func:`settings_for` picks up a settings dict already placed on the
benchmark context, else loads the file.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "completeness": {
        "enabled": False,
        "tolerance_m": 0.10,
        "min_instance_share": 0.50,
        "point_stride": 4,
    },
    "cleanliness": {
        "enabled": False,
        "tiny_wall_m": 0.30,
        "duplicate_distance_m": 0.15,
        "duplicate_overlap": 0.50,
        "jitter_min_m": 0.01,
        "jitter_max_m": 0.10,
        "room_buffer_m": 0.05,
        "auto_zone": False,
        "zone": None,
    },
    "ground_truth": {
        "enabled": False,
        "measures_file": "reports/gt_measures.csv",
        "outline_file": "reports/gt_outline.json",
    },
    "wall_sharpness": {
        "enabled": True,
        "window_m": 0.30,
        "end_margin_m": 0.15,
        "min_points": 200,
    },
    "degraded": {
        "enabled": False,
        "keep": 0.25,
        "wall_drop": 0.60,
        "seed": 17,
    },
}


def _default_repo_root() -> Path:
    """``measure.REPO_ROOT`` when importable, else the source root (lazy import avoids a cycle)."""
    try:
        from samcloud.bench.measure import REPO_ROOT  # noqa: PLC0415 - lazy on purpose

        return Path(REPO_ROOT)
    except Exception:  # noqa: BLE001 - the import only provides the default root
        return Path(__file__).resolve().parents[2]


def load_bench_settings(repo_root: Path | str | None = None) -> dict[str, Any]:
    """``config/bench.yml`` deep-merged over :data:`DEFAULTS`; never raises on a missing/broken file."""
    from samcloud.core.configuration import (  # noqa: PLC0415 - lazy on purpose
        deep_merge,
        load_global_config,
    )
    import yaml  # noqa: PLC0415 - PyYAML is a core dependency

    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    try:
        config = (
            load_global_config("bench.yml")
            if (root / "config" / "bench.yml").is_file()
            else {}
        )
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return copy.deepcopy(DEFAULTS)
    try:
        return deep_merge(DEFAULTS, config)
    except (OSError, ValueError, TypeError):
        return copy.deepcopy(DEFAULTS)


def settings_for(ctx: Any) -> dict[str, Any]:
    """``ctx.bench_settings`` when it is a dict, else the loaded ``config/bench.yml`` settings."""
    settings = getattr(ctx, "bench_settings", None)
    return settings if isinstance(settings, dict) else load_bench_settings()


__all__ = [
    "DEFAULTS",
    "fixed_benchmark_model",
    "load_bench_settings",
    "settings_for",
]


def fixed_benchmark_model(provider: str | None, model: str | None, project: Path | str | None = None
                          ) -> tuple[str | None, str | None]:
    """Freeze automatic Claude choices at the shipped reference model for reproducible measurements."""
    from samcloud.assistant.settings import AUTO_OPUS, CLAUDE_MODELS, CLAUDE_PROVIDERS, automatic_opus

    if model and model != AUTO_OPUS:
        return provider, model
    if not provider:
        from samcloud.dxf.ai_review import resolve_settings

        settings = resolve_settings(project_dir=project, model=model)
        if settings and settings.provider in CLAUDE_PROVIDERS:
            provider, model = settings.provider, settings.model
    if automatic_opus(provider, model or ""):
        return provider, CLAUDE_MODELS[0][0]
    return provider, model
