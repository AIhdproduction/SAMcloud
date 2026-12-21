# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Read global YAML configuration files.

Experiments can lay an optional overlay over the global files without editing them: the environment
variable ``SAMCLOUD_CONFIG_OVERLAY`` names a YAML file whose top-level keys are config file stems
(``colmap``, ``geometry``, ``class_profiles``, ...).  Each section is deep-merged into that file's
content when it is loaded.  Without the variable every file loads unchanged.
"""

import copy
import json
import os
from pathlib import Path
from typing import Any

import yaml
from pyproj import CRS
from pyproj.exceptions import CRSError

from samcloud.core.paths import CONFIG_DIRECTORY

CONFIG_OVERLAY_ENV = "SAMCLOUD_CONFIG_OVERLAY"
CONFIG_OVERLAY_REPORT = "config_overlay_applied.json"


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML mapping and return an empty mapping for an empty file."""
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must contain a mapping: {path}")
    return data


def deep_merge(base: Any, overlay: Any) -> Any:
    """``overlay`` merged into a copy of ``base``: mappings merge key by key, everything else is replaced."""
    if not isinstance(base, dict) or not isinstance(overlay, dict):
        return copy.deepcopy(overlay)
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        merged[key] = deep_merge(merged[key], value) if key in merged else copy.deepcopy(value)
    return merged


def config_overlay_path() -> Path | None:
    """The overlay file named by ``SAMCLOUD_CONFIG_OVERLAY``, or None when the variable is unset/empty."""
    value = os.environ.get(CONFIG_OVERLAY_ENV, "").strip().strip('"')
    if not value:
        return None
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f"{CONFIG_OVERLAY_ENV} names a missing file: {path}")
    return path


def load_config_overlay() -> dict[str, Any]:
    """The overlay mapping (file stem -> section), empty without an overlay."""
    path = config_overlay_path()
    return {} if path is None else load_yaml(path)


def _overlay_section(name: str) -> str:
    return Path(name).stem


def apply_config_overlay(name: str, data: dict[str, Any]) -> dict[str, Any]:
    """``data`` of config file ``name`` with the overlay section for that file deep-merged (unchanged without one)."""
    section = load_config_overlay().get(_overlay_section(name))
    if section is None:
        return data
    if not isinstance(section, dict):
        raise ValueError(f"Config overlay section '{_overlay_section(name)}' must be a mapping")
    return deep_merge(data, section)


def load_global_config(name: str) -> dict[str, Any]:
    """Load a named configuration file from the central config directory (plus the optional overlay)."""
    return apply_config_overlay(name, load_yaml(CONFIG_DIRECTORY / name))


def effective_config_file(name: str, directory: Path | str | None) -> Path:
    """Path of config file ``name`` for a subprocess: the global file, or a merged copy in ``directory``.

    The merged copy (``config_overlay_<stem>.yml``) is only written when the overlay has a section for
    this file; otherwise the global path is returned unchanged.
    """
    source = CONFIG_DIRECTORY / name
    if _overlay_section(name) not in load_config_overlay() or directory is None:
        return source
    merged = apply_config_overlay(name, load_yaml(source) if source.is_file() else {})
    target = Path(directory) / f"config_overlay_{_overlay_section(name)}.yml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(merged, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def write_config_overlay_report(report_dir: Path | str) -> Path | None:
    """Record the applied overlay (path + content) in ``report_dir``; nothing is written without an overlay."""
    path = config_overlay_path()
    if path is None:
        return None
    target = Path(report_dir) / CONFIG_OVERLAY_REPORT
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"path": str(path.resolve()), "content": load_yaml(path)}, indent=2, default=str),
                      encoding="utf-8")
    return target


def load_dxf_export_config() -> dict[str, Any]:
    """Load DXF export defaults, including automatic project-mode detection."""
    return load_global_config("dxf_export.yaml")


def load_export_crs_presets() -> dict[str, dict[str, Any]]:
    """Load and validate ordered LAS export CRS presets."""
    configuration = load_global_config("export_crs.yml")
    presets = configuration.get("presets")
    if not isinstance(presets, dict):
        raise ValueError("Export CRS configuration must contain a 'presets' mapping")

    validated: dict[str, dict[str, Any]] = {}
    for key, preset in presets.items():
        entry = str(key)
        if not isinstance(preset, dict):
            raise ValueError(f"Invalid export CRS preset '{entry}': entry must be a mapping")
        label = preset.get("label")
        target = preset.get("target")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Invalid export CRS preset '{entry}': label is required")
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"Invalid export CRS preset '{entry}': target is required")
        if target.strip().upper() != "LOCAL":
            try:
                CRS.from_user_input(target)
            except CRSError as error:
                raise ValueError(
                    f"Invalid export CRS preset '{entry}': target {target!r} is not a valid PROJ CRS"
                ) from error
        required_grids = preset.get("required_grids", [])
        if not isinstance(required_grids, list) or not all(
            isinstance(grid, str) and grid.strip() for grid in required_grids
        ):
            raise ValueError(
                f"Invalid export CRS preset '{entry}': required_grids must be a list of filenames"
            )
        validated[entry] = {
            **preset,
            "label": label,
            "target": target,
            "required_grids": required_grids,
        }
    return validated
