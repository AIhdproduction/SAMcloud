# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Per-project SAM3 class customisation (edited prompts and added classes).

A project with customised classes gets its own ``config/classes.json`` that every pipeline step,
the LAS export and the viewers read instead of the global ``config/classes.json``. Standard classes
keep their ids and names (step 6 and the geometry rules address them by name); own classes are
appended, so existing ids never shift. FlurSeg has a fixed class set and ignores customisation.
"""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
from typing import Any

from samcloud.core.paths import CONFIG_DIRECTORY
from samcloud.classification.profiles import load_cyclone_codes

PROJECT_CLASSES_RELATIVE = Path("config") / "classes.json"
CUSTOM_LAS_CODE_START = 200
CUSTOM_CLASS_LIMIT = 255
LEGACY_CUSTOM_CODES = frozenset({82, 83})  # were custom slots before becoming Road marking / Path
_HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")


def global_classes_path() -> Path:
    return CONFIG_DIRECTORY / "classes.json"


def project_classes_path(project_directory: Path | str | None) -> Path:
    """The project's own classes.json when it exists, otherwise the global one."""
    if project_directory:
        candidate = Path(project_directory) / PROJECT_CLASSES_RELATIVE
        if candidate.is_file():
            return candidate
    return global_classes_path()


def _free_custom_codes() -> list[int]:
    """LAS codes offered to new custom classes: custom slots at or above ``CUSTOM_LAS_CODE_START``."""
    return sorted(
        code for code, entry in load_cyclone_codes().items()
        if entry.get("custom") and code >= CUSTOM_LAS_CODE_START
    )


def upgrade_classes_config(config: dict, reference: dict | None = None) -> dict:
    """Return a copy of a project class file with the prompt upgrades it has not seen yet.

    A project file is a full snapshot of the classes of the day it was written. ``class_upgrades`` of the global file
    lists what later revisions added; only that is merged, so edited prompt lists, own classes, every class id and the
    position of every existing fine term stay. A file of the current revision is never touched: a prompt somebody
    removed there stays removed.
    """
    config = deepcopy(config)
    reference = reference if reference is not None else json.loads(global_classes_path().read_text(encoding="utf-8"))
    stored = int(config.get("classes_revision", 1) or 1)
    for upgrade in reference.get("class_upgrades") or []:
        revision = int(upgrade["revision"])
        if revision <= stored:
            continue
        for class_set, change in upgrade.items():
            if class_set != "revision" and _is_class_snapshot(config, class_set, change):
                _apply_class_upgrade(config, reference, class_set, change)
                config["classes_revision"] = revision
    return config


def _is_class_snapshot(config: dict, class_set: str, change: dict) -> bool:
    """Whether ``config`` really carries this standard class set (and is not some other class list)."""
    entries = config.get(class_set)
    prompts = (config.get("prompts") or {}).get(class_set)
    if not isinstance(entries, list) or not isinstance(prompts, list) or len(entries) != len(prompts):
        return False
    if not (config.get("las_codes") or {}).get(class_set):
        return False
    return set(change.get("prompts") or {}) <= {class_name(entry) for entry in entries}


def _apply_class_upgrade(config: dict, reference: dict, class_set: str, change: dict) -> None:
    entries, prompts = config[class_set], config["prompts"][class_set]
    names = [class_name(entry) for entry in entries]
    standard = {class_name(entry) for entry in reference[class_set]}
    for name in change.get("append", []):
        if name in names or len(entries) >= CUSTOM_CLASS_LIMIT - 1:
            continue
        index = next(i for i, entry in enumerate(reference[class_set]) if class_name(entry) == name)
        for key in ("las_codes", "colors", "labels_de"):
            values = config.get(key, {}).get(class_set)
            source = reference[key][class_set]
            offset = len(source) - len(reference[class_set])
            if values is not None and len(values) == len(entries) + offset:
                values.append(source[index + offset])
        entries.append(reference[class_set][index])
        prompts.append(deepcopy(reference["prompts"][class_set][index]))
        names.append(name)
    # A prompt that an own class already queries stays with that class.
    owned = {str(item).strip().lower() for name, group in zip(names, prompts) if name not in standard
             for item in ([group] if isinstance(group, str) else group)}
    for name, additions in (change.get("prompts") or {}).items():
        index = names.index(name)
        original = [prompts[index]] if isinstance(prompts[index], str) else list(prompts[index])
        values = list(original)
        values += [item for item in additions.get("add", []) if item not in values and item not in owned]
        first = additions.get("first")  # the generic prompt of a class, which never names an instance
        if first in values:
            values.remove(first)
            values.insert(0, first)
        if values != original:
            prompts[index] = values
            entries[index] = ", ".join([name, *values])
    if "instance_classes" not in config:
        config["instance_classes"] = deepcopy(reference.get("instance_classes", {}))
    listed = config["instance_classes"].setdefault(class_set, [])
    listed.extend(item for item in change.get("instance_classes", []) if item not in listed)
    terms = config.setdefault("fine_terms", {}).setdefault(class_set, [])
    terms.extend(term for term in (reference.get("fine_terms") or {}).get(class_set, []) if term not in terms)
    owners = config.setdefault("fine_term_classes", {}).setdefault(class_set, {})
    for term, code in (reference.get("fine_term_classes") or {}).get(class_set, {}).items():
        owners.setdefault(term, code)
    for key in ("fine_aliases", "instance_labels_de", "instance_label_aliases"):
        if reference.get(key):
            values = config.setdefault(key, {})
            for term, value in reference[key].items():
                values.setdefault(term, value)


def migrate_classes_config(config: dict) -> dict:
    """Return an in-memory Cyclone-safe migration of a legacy project class configuration."""
    global_config = json.loads(global_classes_path().read_text(encoding="utf-8"))
    config = upgrade_classes_config(config, global_config)
    if "suppress" not in config:
        config["suppress"] = deepcopy(global_config.get("suppress", {}))
    if "instance_classes" not in config:
        config["instance_classes"] = deepcopy(global_config.get("instance_classes", {}))
    if "instance_labels_de" not in config:
        config["instance_labels_de"] = deepcopy(global_config.get("instance_labels_de", {}))
    if "instance_label_aliases" not in config:
        config["instance_label_aliases"] = deepcopy(global_config.get("instance_label_aliases", {}))
    custom_codes = _free_custom_codes()
    # Codes a legacy project may legitimately hold: every registry custom slot plus the former custom 82/83.
    stored_custom_codes = {code for code, entry in load_cyclone_codes().items() if entry.get("custom")} | LEGACY_CUSTOM_CODES
    for class_set in ("outdoor", "indoor"):
        codes = config.get("las_codes", {}).get(class_set)
        entries = config.get(class_set)
        if not isinstance(codes, list) or not isinstance(entries, list):
            continue
        global_codes = global_config["las_codes"][class_set]
        standard_codes = {
            class_name(entry): global_codes[index]
            for index, entry in enumerate(global_config[class_set], start=1)
        }
        standard_values = set(standard_codes.values())
        standard_values = set(standard_codes.values())
        migrated = [global_codes[0]]
        used = {global_codes[0]}
        for index, entry in enumerate(entries, start=1):
            name = class_name(entry)
            if name in standard_codes:
                migrated.append(standard_codes[name])
                used.add(standard_codes[name])
                continue
            current = codes[index] if index < len(codes) else None
            # Codes already stored in a project file are never renumbered, even below 200.
            if current not in stored_custom_codes or current in used or current in standard_values:
                current = next((code for code in custom_codes if code not in used), None)
                if current is None:
                    raise ValueError("Keine freien LAS-Klassencodes mehr")
            migrated.append(current)
            used.add(current)
        config.setdefault("las_codes", {})[class_set] = migrated
    return config


def load_project_classes(project_directory: Path | str | None) -> dict:
    """Load effective project classes and migrate legacy codes in memory only."""
    return migrate_classes_config(json.loads(project_classes_path(project_directory).read_text(encoding="utf-8")))


def cloud_classes(project_directory: Path | str | None) -> dict:
    """Classes of the ``scalar_class`` ids in the project's classified cloud.

    One laser scan or combined photo capture can hold indoor and outdoor points. Its cloud uses the ids of the project's class set, followed by the
    classes only the other set has. The classifier keeps using ``load_project_classes``: more prompts would change it.
    """
    config = load_project_classes(project_directory)
    from samcloud.scan_cad.project import is_combined, is_scan_project

    if not project_directory or not (is_scan_project(project_directory) or is_combined(project_directory)):
        return config
    own = {name: list(config["las_codes"][name]) for name in ("indoor", "outdoor")}
    source = deepcopy(config)
    for class_set, other in (("indoor", "outdoor"), ("outdoor", "indoor")):
        for number, code in enumerate(own[other]):
            if number == 0 or code in own[class_set]:
                continue
            config[class_set].append(source[other][number - 1])
            config["prompts"][class_set].append(source["prompts"][other][number - 1])
            for key in ("las_codes", "colors", "labels_de"):
                config[key][class_set].append(source[key][other][number])
    return config


def _migrate_custom_codes(path: Path) -> dict:
    """Compatibility wrapper returning the in-memory migration without writing it."""
    return migrate_classes_config(json.loads(path.read_text(encoding="utf-8")))


def _atomic_write_classes(path: Path, config: dict) -> None:
    """Persist an explicitly rebuilt project class configuration atomically."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def class_name(entry: str) -> str:
    """Class name of a ``"name, prompt, prompt"`` class-set entry."""
    return entry.split(",", 1)[0].strip()


def standard_classes(class_set: str, config: dict | None = None) -> list[dict[str, Any]]:
    """Standard classes of a class set: name, German label and prompts (for the class editor)."""
    config = config if config is not None else json.loads(global_classes_path().read_text(encoding="utf-8"))
    entries = config[class_set]
    prompts = config.get("prompts", {}).get(class_set) or [
        [part.strip() for part in entry.split(",")[1:] if part.strip()] for entry in entries
    ]
    labels = config.get("labels_de", {}).get(class_set) or []
    return [
        {"name": class_name(entry), "label": labels[index + 1] if index + 1 < len(labels) else class_name(entry),
         "prompts": list(prompts[index])}
        for index, entry in enumerate(entries)
    ]


def _clean_prompts(values: Any, owner: str) -> list[str]:
    if isinstance(values, str):
        values = values.split(",")
    prompts = []
    for value in values or []:
        prompt = str(value).strip()
        if prompt and prompt not in prompts:
            prompts.append(prompt)
    if not prompts:
        raise ValueError(f"Klasse '{owner}' braucht mindestens einen Prompt")
    return prompts


def normalize_customization(customization: dict | None, class_set: str, config: dict | None = None) -> dict:
    """Validate a customisation; returns ``{"prompts": {...}, "added": [...]}`` with only real changes."""
    config = config if config is not None else json.loads(global_classes_path().read_text(encoding="utf-8"))
    if class_set not in {"outdoor", "indoor"}:
        raise ValueError(f"Unsupported class set: {class_set}")
    customization = customization or {}
    defaults = {item["name"]: item for item in standard_classes(class_set, config)}
    prompts: dict[str, list[str]] = {}
    for name, values in (customization.get("prompts") or {}).items():
        if name not in defaults:
            raise ValueError(f"Unbekannte Standardklasse: {name}")
        cleaned = _clean_prompts(values, name)
        if cleaned != defaults[name]["prompts"]:
            prompts[name] = cleaned
    added: list[dict[str, Any]] = []
    names = {name.lower() for name in defaults}
    for item in customization.get("added") or []:
        name = " ".join(str(item.get("name", "")).strip().lower().split())
        if not name:
            raise ValueError("Eigene Klasse braucht einen Namen")
        if "," in name:
            raise ValueError(f"Klassenname darf kein Komma enthalten: {name}")
        if name in names:
            raise ValueError(f"Klasse existiert bereits: {name}")
        names.add(name)
        color = str(item.get("color") or "#FF00FF").upper()
        if not _HEX_COLOR.match(color):
            raise ValueError(f"Ungültige Farbe für '{name}': {color}")
        added.append({
            "name": name,
            "label": str(item.get("label") or "").strip() or name.title(),
            "prompts": _clean_prompts(item.get("prompts") or [name], name),
            "color": color,
        })
    if len(defaults) + len(added) > CUSTOM_CLASS_LIMIT:
        raise ValueError(f"Höchstens {CUSTOM_CLASS_LIMIT} Klassen möglich")
    return {"prompts": prompts, "added": added}


def is_customized(customization: dict | None) -> bool:
    return bool(customization and (customization.get("prompts") or customization.get("added")))


def build_custom_classes(class_set: str, customization: dict | None, config: dict | None = None) -> dict:
    """Return a full classes.json with the customisation applied to ``class_set``."""
    base = migrate_classes_config(config if config is not None else json.loads(global_classes_path().read_text(encoding="utf-8")))
    custom = normalize_customization(customization, class_set, base)
    standard = standard_classes(class_set, base)
    prompts = [custom["prompts"].get(item["name"], item["prompts"]) for item in standard]
    entries = [", ".join([item["name"], *values]) for item, values in zip(standard, prompts)]
    las_codes = list(base.get("las_codes", {}).get(class_set) or [])
    colors = list(base.get("colors", {}).get(class_set) or [])
    labels = list(base.get("labels_de", {}).get(class_set) or [])
    used_codes = set(las_codes)
    custom_codes = _free_custom_codes()
    available_codes = [code for code in custom_codes if code not in used_codes]
    for item in custom["added"]:
        entries.append(", ".join([item["name"], *item["prompts"]]))
        prompts.append(item["prompts"])
        if not available_codes:
            raise ValueError("Keine freien LAS-Klassencodes mehr")
        next_code = available_codes.pop(0)
        used_codes.add(next_code)
        if las_codes:
            las_codes.append(next_code)
        if colors:
            colors.append(item["color"])
        if labels:
            labels.append(item["label"])
    base[class_set] = entries
    base.setdefault("prompts", {})[class_set] = prompts
    if las_codes:
        base["las_codes"][class_set] = las_codes
    if colors:
        base["colors"][class_set] = colors
    if labels:
        base["labels_de"][class_set] = labels
    base["source"] = f"{base.get('source', 'config/classes.json')} + project customisation"
    return base


def write_project_classes(project_directory: Path, class_set: str, customization: dict | None) -> Path | None:
    """Write the project's classes.json for a customisation; returns None when nothing is customised."""
    if not is_customized(customization):
        return None
    path = Path(project_directory) / PROJECT_CLASSES_RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_classes(path, build_custom_classes(class_set, customization))
    return path
