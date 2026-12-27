# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Project settings of the splat step: ``settings.splat: {enabled, quality, trainer, start_cloud}`` in project.samcloud.yml."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from samcloud.acquisition.scan import is_scan
from samcloud.core.configuration import load_yaml
from samcloud.core.project_manager import PROJECT_FILENAME, ProjectManager

QUALITIES = ("fine", "compact", "rooms")
DEFAULT_QUALITY = "fine"
TRAINERS = ("gsplat", "perf_gs")  # perf_gs: not for commercial use
DEFAULT_TRAINER = "gsplat"
START_CLOUDS = ("finished", "dense")  # finished: the classified, refined and filtered cloud (finished_cloud.py)


def _stored(project: Mapping[str, Any] | None) -> Mapping[str, Any]:
    stored = ((project or {}).get("settings") or {}).get("splat")
    return stored if isinstance(stored, Mapping) else {}


def chosen_trainer(project: Mapping[str, Any] | None) -> str | None:
    """The trainer somebody picked for this project, None while it follows the default."""
    trainer = _stored(project).get("trainer")
    return trainer if trainer in TRAINERS else None


def start_cloud(project: Mapping[str, Any] | None) -> str:
    """Which cloud a splat starts from; ``dense`` only when the project file says so."""
    chosen = _stored(project).get("start_cloud")
    return chosen if chosen in START_CLOUDS else START_CLOUDS[0]


def splat_settings(project: Mapping[str, Any] | None) -> dict[str, Any]:
    """``{"enabled", "quality", "trainer"}`` of a loaded project file; always disabled for a laser scan."""
    stored = _stored(project)
    quality = stored.get("quality")
    return {"enabled": bool(stored.get("enabled", False)) and not is_scan(project),
            "quality": quality if quality in QUALITIES else DEFAULT_QUALITY,
            "trainer": chosen_trainer(project) or DEFAULT_TRAINER}


def read_splat_settings(project_dir: Path | str) -> dict[str, Any]:
    return splat_settings(load_yaml(Path(project_dir) / PROJECT_FILENAME))


def write_splat_settings(project_dir: Path | str, *, enabled: bool | None = None, quality: str | None = None,
                         trainer: str | None = None) -> dict[str, Any]:
    """Change the given values, keep the others; returns the stored settings."""
    if quality is not None and quality not in QUALITIES:
        raise ValueError(f"Unknown splat quality: {quality}")
    if trainer is not None and trainer not in TRAINERS:
        raise ValueError(f"Unknown splat trainer: {trainer}")
    manager, directory = ProjectManager(), Path(project_dir)
    project = manager.load(directory)
    if enabled and is_scan(project):
        raise ValueError("A laser scan project has no photos for a splat")
    current, picked = splat_settings(project), trainer or chosen_trainer(project)
    if enabled is not None:
        current["enabled"] = bool(enabled)
    if quality is not None:
        current["quality"] = quality
    if trainer is not None:
        current["trainer"] = trainer
    # Only a trainer somebody picked is stored: a project from before the choice keeps its finished splat as current.
    kept = {"start_cloud": "dense"} if start_cloud(project) == "dense" else {}
    project.setdefault("settings", {})["splat"] = {**{key: value for key, value in current.items() if key != "trainer" or picked}, **kept}
    manager.save(directory, project)
    return current
