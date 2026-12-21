# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Settings of the agent scripts: the ``scripts_*`` keys of ``config/ai_assistant.yaml`` (defaults, committed),
overlaid by the same keys in the user's ``ai_settings.yaml``.  Read on every call (cheap, small files)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from samcloud.core import secretfile


@dataclass
class ScriptSettings:
    scripts_enabled: bool = True  # the agent may write and run sandboxed scripts (run_script + adopted tools)
    scripts_auto_adopt: bool = True  # adopt a candidate automatically when the rule below holds
    scripts_min_projects: int = 3  # distinct projects (project hash) a candidate must have helped on
    scripts_max_reject_ratio: float = 0.5  # QA rejections / proposed edits must stay below this
    scripts_min_mean_delta: float = 0.0  # mean score delta (after - before) must be above this
    scripts_crash_window: int = 3  # no crash / timeout in the last N runs
    scripts_retire_after_failures: int = 3  # consecutive failed runs -> retired (never deleted)
    scripts_timeout_s: float = 20.0  # wall clock per script call
    scripts_memory_mb: int = 1024  # memory limit of the script process (Windows Job Object / POSIX RLIMIT_AS)
    scripts_max_code_chars: int = 20000
    scripts_max_output_kb: int = 512  # JSON the script may return
    scripts_max_input_mb: int = 16  # snapshot handed to the script
    scripts_max_edits: int = 50  # edit proposals accepted from one call
    scripts_max_new_per_run: int = 8  # new candidates one review may create (more run, but are not stored)
    # expert-script tournament (P3, samcloud/assistant/scripts/tournament.py)
    scripts_tournament: bool = True  # run the slot tournament before the review batches + the improve tool
    scripts_tournament_timeout_s: float = 20.0  # wall clock per version run
    scripts_tournament_min_gain: float = 0.05  # total score points a version must beat v0 by (guard ok on both headlines)
    scripts_tournament_max_merge: int = 4  # extra versions merged per slot for elements the winner did not touch
    scripts_tournament_max_new_per_run: int = 3  # new versions the AI may add in one review
    scripts_retire_min_runs: int = 10  # runs before a version can be retired
    scripts_retire_negative_share: float = 0.6  # share of runs with a negative delta that counts as "consistently worse"
    scripts_slot_max_active: int = 6  # active versions per slot (beyond: the worst proven ones retire, new ones wait)
    scripts_evidence_max_kb: int = 512  # JSON size of one evidence package
    scripts_holdout_projects: list = field(default_factory=lambda: [
        "buero_v1_360_bench", "test_handy_video_1tag_v2_bench", "drohnenrekonstruktion_3d_test_gcp_bench"])


def _bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off"):
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _apply(settings: ScriptSettings, data: dict[str, Any]) -> None:
    for item in fields(ScriptSettings):
        if item.name not in data:
            continue
        current = getattr(settings, item.name)
        value = data[item.name]
        try:
            if isinstance(current, list):
                if isinstance(value, (list, tuple)):
                    setattr(settings, item.name, [str(entry) for entry in value if str(entry).strip()])
                continue
            if isinstance(current, bool):
                setattr(settings, item.name, _bool(value, current))
            elif isinstance(current, int):
                setattr(settings, item.name, max(0, int(float(value))))
            elif isinstance(current, float):
                setattr(settings, item.name, max(0.0, float(value)))
        except (TypeError, ValueError):
            continue


def _paths() -> tuple[Path, Path | None]:
    from samcloud.assistant import settings as assistant_settings

    try:
        user = assistant_settings.user_settings_path()
    except Exception:  # noqa: BLE001
        user = None
    return assistant_settings.DEFAULTS_PATH, user


def load_script_settings() -> ScriptSettings:
    """Defaults merged with ``config/ai_assistant.yaml`` and the user file; ``SAMCLOUD_AI_SCRIPTS=0`` switches the
    scripts off for one process.  Never raises."""
    settings = ScriptSettings()
    try:
        defaults_path, user_path = _paths()
        for path in (defaults_path, user_path):
            if path is None:
                continue
            data = secretfile.read_yaml(path)
            if data:
                _apply(settings, data)
    except Exception:  # noqa: BLE001 - broken settings never break a review
        pass
    try:  # an experiment overlay (SAMCLOUD_CONFIG_OVERLAY, section "ai_assistant") wins over both files
        from samcloud.core.configuration import load_config_overlay

        section = load_config_overlay().get("ai_assistant")
        if isinstance(section, dict):
            _apply(settings, section)
    except Exception:  # noqa: BLE001
        pass
    env = os.environ.get("SAMCLOUD_AI_SCRIPTS")
    if env is not None and env.strip():
        settings.scripts_enabled = _bool(env, settings.scripts_enabled)
    return settings
