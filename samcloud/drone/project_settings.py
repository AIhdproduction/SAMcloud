# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Per-project settings of the outdoor environment chain, set in the app (DXF/IFC page of drone projects).

The global defaults live in ``config/drone_outdoor.yaml``; a project may override single keys in
``<project>/products/environment/settings.json`` (nested like the yaml, e.g. ``{"dxf": {"labels": {"enabled": false}}}``).
``samcloud.drone.run_environment`` merges them over the yaml when it runs without an explicit config.
Light module (no heavy imports): the UI reads and writes it directly.
"""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

SETTINGS_FILE = Path("products") / "environment" / "settings.json"
#: Keys the app may set (dotted path -> type); everything else in the file is ignored.
ALLOWED_KEYS: dict[str, type] = {"dxf.labels.enabled": bool}


def settings_path(project_dir: Path | str) -> Path:
    return Path(project_dir) / SETTINGS_FILE


def read_overrides(project_dir: Path | str) -> dict[str, Any]:
    """The project's overrides restricted to :data:`ALLOWED_KEYS` (nested dict; {} without file or on a broken file)."""
    path = settings_path(project_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, Any] = {}
    for dotted, kind in ALLOWED_KEYS.items():
        value: Any = data
        for part in dotted.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        if isinstance(value, kind):
            node = out
            *parents, leaf = dotted.split(".")
            for part in parents:
                node = node.setdefault(part, {})
            node[leaf] = value
    return out


def _merge(base: dict, extra: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def apply_overrides(config: dict, project_dir: Path | str) -> dict:
    """``config`` with the project's overrides merged over it (a new dict; ``config`` stays unchanged)."""
    return _merge(config, read_overrides(project_dir))


def set_override(project_dir: Path | str, dotted: str, value: Any) -> bool:
    """Store one allowed key; returns whether the stored value changed."""
    if dotted not in ALLOWED_KEYS or not isinstance(value, ALLOWED_KEYS[dotted]):
        raise ValueError(f"not a project setting: {dotted}={value!r}")
    path = settings_path(project_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    node = data
    *parents, leaf = dotted.split(".")
    for part in parents:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    if node.get(leaf) == value:
        return False
    node[leaf] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return True


def outdoor_labels_enabled(project_dir: Path | str, config: dict | None = None) -> bool:
    """Whether the outdoor plan of this project gets the survey-plan labels (project setting over ``dxf.labels.enabled``)."""
    if config is None:
        from samcloud.drone.contracts import load_drone_config

        config = load_drone_config()
    labels = (apply_overrides(config, project_dir).get("dxf") or {}).get("labels", True)
    if isinstance(labels, bool):
        return labels
    return bool((labels or {}).get("enabled", True))
