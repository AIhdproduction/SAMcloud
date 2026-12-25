# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Project settings of the splat step: ``settings.splat: {enabled, quality}`` in project.samcloud.yml."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from samcloud.acquisition.scan import is_scan
from samcloud.core.configuration import load_yaml
from samcloud.core.project_manager import PROJECT_FILENAME, ProjectManager

QUALITIES = ("fine", "compact", "rooms")
DEFAULT_QUALITY = "fine"


def splat_settings(project: Mapping[str, Any] | None) -> dict[str, Any]:
    """``{"enabled", "quality"}`` of a loaded project file; always disabled for a laser scan."""
    stored = ((project or {}).get("settings") or {}).get("splat")
    stored = stored if isinstance(stored, Mapping) else {}
    quality = stored.get("quality")
    return {"enabled": bool(stored.get("enabled", False)) and not is_scan(project),
            "quality": quality if quality in QUALITIES else DEFAULT_QUALITY}


def read_splat_settings(project_dir: Path | str) -> dict[str, Any]:
    return splat_settings(load_yaml(Path(project_dir) / PROJECT_FILENAME))


def write_splat_settings(project_dir: Path | str, *, enabled: bool | None = None, quality: str | None = None) -> dict[str, Any]:
    """Change the given values, keep the others; returns the stored settings."""
    if quality is not None and quality not in QUALITIES:
        raise ValueError(f"Unknown splat quality: {quality}")
    manager, directory = ProjectManager(), Path(project_dir)
    project = manager.load(directory)
    if enabled and is_scan(project):
        raise ValueError("A laser scan project has no photos for a splat")
    current = splat_settings(project)
    if enabled is not None:
        current["enabled"] = bool(enabled)
    if quality is not None:
        current["quality"] = quality
    project.setdefault("settings", {})["splat"] = current
    manager.save(directory, project)
    return current
