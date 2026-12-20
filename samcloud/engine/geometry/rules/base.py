# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Rule registry and NaN-tolerant feature predicates."""

from __future__ import annotations

from typing import Callable

import numpy as np


Rule = Callable[[dict[str, np.ndarray], dict], np.ndarray]


def at_most(values: np.ndarray, threshold: float | None) -> np.ndarray:
    """Pass values below a threshold and NaN values without geometric evidence."""
    if threshold is None:
        return np.ones(len(values), dtype=bool)
    return ~np.isfinite(values) | (values <= threshold)


def at_least(values: np.ndarray, threshold: float | None) -> np.ndarray:
    """Pass values above a threshold and NaN values without geometric evidence."""
    if threshold is None:
        return np.ones(len(values), dtype=bool)
    return ~np.isfinite(values) | (values >= threshold)


def basic_hag(features: dict[str, np.ndarray], cfg: dict) -> np.ndarray:
    """Apply optional minimum and maximum HAG plausibility bounds."""
    return at_least(features["hag"], cfg.get("min_hag")) & at_most(features["hag"], cfg.get("max_hag"))


def _load_rules() -> dict[str, Rule]:
    """Import class modules only after shared predicates are defined."""
    from . import building, construction_machinery, curb, fence, ground, low_vegetation
    from . import overhead_power_line, road, sidewalk, traffic_sign, tree, vehicle, water
    return {
        "ground": ground.passes,
        "road": road.passes,
        "sidewalk": sidewalk.passes,
        "curb": curb.passes,
        "water": water.passes,
        "low vegetation": low_vegetation.passes,
        "tree": tree.passes,
        "building": building.passes,
        "vehicle": vehicle.passes,
        "fence": fence.passes,
        # The class is called "power line" in config/classes.json; the old key stays for compatibility.
        "power line": overhead_power_line.passes,
        "overhead power line": overhead_power_line.passes,
        "traffic sign": traffic_sign.passes,
        "construction machinery": construction_machinery.passes,
    }


RULES = _load_rules()

# Former rule/config keys that name an existing class differently: old key -> class name.
RULE_NAME_ALIASES = {"overhead power line": "power line"}


def rule_config(class_name: str, config: dict) -> dict:
    """Configuration of a class rule, also found under a former key of the same class."""
    if class_name in config:
        return config.get(class_name) or {}
    for old, current in RULE_NAME_ALIASES.items():
        if class_name == current and old in config:
            return config.get(old) or {}
        if class_name == old and current in config:
            return config.get(current) or {}
    return {}


def class_id_for_rule_name(name: str, name_to_id: dict[str, int]) -> int | None:
    """Class id of a configured name, accepting former rule keys."""
    if name in name_to_id:
        return name_to_id[name]
    current = RULE_NAME_ALIASES.get(name)
    return name_to_id.get(current) if current else None


def passes_for_class(class_name: str, features: dict[str, np.ndarray], config: dict) -> np.ndarray:
    """Return a pass mask; classes without a configured rule deliberately pass."""
    rule = RULES.get(class_name)
    if rule is None:
        return np.ones(len(features["hag"]), dtype=bool)
    return rule(features, rule_config(class_name, config))
