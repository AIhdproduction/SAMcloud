# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Settings of the class refinement stage (``config/class_refine.yml``)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from samcloud.core.paths import CONFIG_DIRECTORY

CONFIG_NAME = "class_refine.yml"
CLASS_SETS = ("outdoor", "indoor")


class RefineConfigError(ValueError):
    """Invalid class refinement configuration."""


def _deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def default_settings() -> dict[str, Any]:
    """The shipped configuration (``config/class_refine.yml`` without any overlay)."""
    path = CONFIG_DIRECTORY / CONFIG_NAME
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_settings(path: Path | str | None = None, overrides: dict | None = None) -> dict[str, Any]:
    """Shipped defaults, deep-merged with ``path`` (a full or partial class_refine.yml) and ``overrides``."""
    settings = default_settings()
    if path is not None and Path(path).is_file() and Path(path).resolve() != (CONFIG_DIRECTORY / CONFIG_NAME).resolve():
        settings = _deep_merge(settings, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    if overrides:
        settings = _deep_merge(settings, overrides)
    return settings


def section_for(settings: dict[str, Any], class_set: str) -> dict[str, Any]:
    """The section of one class set; validates mode and rule names."""
    if class_set not in CLASS_SETS:
        raise RefineConfigError(f"class_refine: unknown class set '{class_set}'")
    section = dict(settings.get(class_set) or {})
    section.setdefault("enabled", False)
    section.setdefault("mode", "apply")
    if section["mode"] not in ("apply", "audit"):
        raise RefineConfigError(f"class_refine.{class_set}.mode must be 'apply' or 'audit'")
    from samcloud.engine.class_refine.rules import INDOOR_RULES, OUTDOOR_RULES

    known = OUTDOOR_RULES if class_set == "outdoor" else INDOOR_RULES
    rules = section.get("rules") or {}
    unknown = sorted(set(rules) - set(known))
    if unknown:
        raise RefineConfigError(f"class_refine.{class_set}.rules: unknown rule(s) {unknown}")
    section["rules"] = rules
    return section
