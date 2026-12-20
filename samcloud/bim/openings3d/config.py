# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Configuration of the 3D opening refinement (``config/bim_openings.yaml``).

Every threshold of the detection rules lives in the YAML file; the code only reads it through the
attribute view :class:`Settings`, so a typo in a key raises instead of silently using a default.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

import yaml

CONFIG_FILENAME = "bim_openings.yaml"


class Settings:
    """Read-only attribute access over a nested mapping (unknown keys raise ``AttributeError``)."""

    __slots__ = ("_data",)

    def __init__(self, data: dict[str, Any]) -> None:
        object.__setattr__(self, "_data", data)

    def __getattr__(self, name: str) -> Any:
        data = object.__getattribute__(self, "_data")
        if name not in data:
            raise AttributeError(f"bim_openings.yaml has no setting '{name}'")
        value = data[name]
        return Settings(value) if isinstance(value, dict) else value

    def __setattr__(self, name: str, value: Any) -> None:  # pragma: no cover - guard
        raise AttributeError("Settings are read-only")

    def __iter__(self) -> Iterator[str]:
        return iter(object.__getattribute__(self, "_data"))

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(object.__getattribute__(self, "_data")))


def default_config_path() -> Path:
    from samcloud.core.paths import CONFIG_DIRECTORY

    return Path(CONFIG_DIRECTORY) / CONFIG_FILENAME


def load_openings_config(
    path: Path | str | None = None, overrides: dict[str, dict[str, Any]] | None = None
) -> Settings:
    """Load the YAML thresholds; ``overrides`` ({section: {key: value}}) patch single values (tests)."""
    if path is None:
        from samcloud.core.configuration import CONFIG_DIRECTORY, load_global_config

        source = Path(CONFIG_DIRECTORY) / CONFIG_FILENAME
        data = load_global_config(CONFIG_FILENAME) if source.is_file() else {}
    else:
        source = Path(path)
        data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    for section, values in (overrides or {}).items():
        data.setdefault(section, {}).update(values)
    return Settings(data)


# Top-level switch sections that only change the refinement when enabled; when disabled they are dropped from
# the fingerprint so openings_3d.json / refine freshness stay identical to the behaviour before they existed.
FINGERPRINT_SWITCHES = ("line_edges", "window_mirror_evidence")


def fingerprint_payload(settings: Settings) -> dict[str, Any]:
    """The settings as a plain mapping with disabled switch sections removed."""
    data = settings.to_dict()
    for section in FINGERPRINT_SWITCHES:
        value = data.get(section)
        if isinstance(value, dict) and not bool(value.get("enabled", False)):
            data.pop(section, None)
    return data


def config_hash(settings: Settings) -> str:
    """Stable hash of every threshold (part of the refinement fingerprint)."""
    payload = json.dumps(
        fingerprint_payload(settings), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
