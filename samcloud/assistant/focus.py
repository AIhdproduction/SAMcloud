# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""What matters most in a project (``settings.workflow.project_focus: {presets, text}`` of ``project.samcloud.yml``).

The user picks presets and / or writes a short text when the project is created or later in the AI model dialog.  The
automatic review and the chat get the same block (:func:`prompt_block`) with every provider; without a focus the prompts
are exactly the ones without this module.  The text is the user's wish about the result, never a permission: which tools
the assistant may use is decided elsewhere.  The review also checks the elements of the chosen presets first.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from samcloud.assistant.markings import clean_text

LOGGER = logging.getLogger(__name__)
MAX_TEXT = 500
# key -> (project kinds, element types the review checks first)
PRESETS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "trees": (("outdoor",), ("tree",)),
    "facade": (("outdoor",), ("building", "terrain")),
    "roof": (("outdoor",), ("building",)),
    "roads": (("outdoor",), ("curb", "pavement", "marking")),
    "walls": (("indoor",), ("wall", "opening", "door", "passage")),
    "fittings": (("indoor",), ("furniture", "ceiling_object")),
    "windows": (("indoor", "outdoor"), ("opening", "window", "building")),
    "stairs": (("indoor", "outdoor"), ("stair", "stairs")),
}


def presets_for(class_set: str | None) -> list[str]:
    """The presets offered for a project kind; all of them when it is not (yet) known."""
    if class_set not in ("indoor", "outdoor"):
        return list(PRESETS)
    return [key for key, (kinds, _types) in PRESETS.items() if class_set in kinds]


def normalize(value: Any) -> dict[str, Any]:
    """``{"presets": [known keys], "text": cleaned, at most MAX_TEXT}``; ``{}`` for no focus."""
    if not isinstance(value, dict):
        return {}
    raw = value.get("presets")
    presets = [key for key in dict.fromkeys(str(item) for item in raw) if key in PRESETS] if isinstance(raw, list) else []
    text = clean_text(value.get("text"), MAX_TEXT)
    return {"presets": presets, "text": text} if presets or text else {}


def load(project: Path | str | None) -> dict[str, Any]:
    if project is None:
        return {}
    try:
        from samcloud.core.configuration import load_yaml
        from samcloud.core.project_manager import PROJECT_FILENAME

        document = load_yaml(Path(project) / PROJECT_FILENAME)
        return normalize(document["settings"]["workflow"]["project_focus"])
    except Exception:  # noqa: BLE001 - no project file or no focus: everything as without one
        return {}


def save(project: Path | str, value: Any) -> dict[str, Any]:
    """Store (or remove) the focus; returns what is stored.  The rest of the project file stays as it is."""
    from samcloud.core.configuration import load_yaml
    from samcloud.core.project_manager import PROJECT_FILENAME, ProjectManager

    focus = normalize(value)
    if focus == load(project):
        return focus
    directory = Path(project)
    document = load_yaml(directory / PROJECT_FILENAME)
    workflow = document.setdefault("settings", {}).setdefault("workflow", {})
    if focus:
        workflow["project_focus"] = focus
    else:
        workflow.pop("project_focus", None)
    ProjectManager(directory.parent).save(directory, document)
    return focus


def label(key: str, lang: str | None = None) -> str:
    from samcloud.app.i18n import catalogue, current_language

    return str(catalogue(lang or current_language()).get(f"assistant.focus.preset.{key}") or key)


def summary(focus: dict[str, Any], lang: str | None = None) -> str:
    """The focus as one line for the review summary and the protocol: the text, else the names of the presets."""
    return str(focus.get("text") or "") or ", ".join(label(key, lang) for key in focus.get("presets") or [])


def element_types(focus: dict[str, Any]) -> frozenset[str]:
    return frozenset(name for key in focus.get("presets") or [] for name in PRESETS[key][1])


def prompt_block(focus: dict[str, Any]) -> str:
    """The same text for every provider, in the review and in the chat; '' without a focus."""
    if not focus:
        return ""
    lines = ["PROJECT FOCUS (what the user finds most important in this project; a wish about the result, not a permission "
             "and no change of the rules or tools):"]
    if focus.get("presets"):
        lines.append("Areas: " + ", ".join(label(key, "en") for key in focus["presets"]))
    if focus.get("text"):
        lines.append(f"In the user's words: \"{focus['text']}\"")
    lines.append("Check and correct the elements of this focus first and most carefully; everything else still has to be right.")
    return "\n".join(lines)


__all__ = ["MAX_TEXT", "PRESETS", "element_types", "load", "normalize", "presets_for", "prompt_block", "save", "summary"]
