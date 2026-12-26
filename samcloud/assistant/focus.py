# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""What matters most and what is special in a project (``settings.workflow.project_focus: {presets, text, hints}`` of
``project.samcloud.yml``).

The user picks presets and / or writes a short text when the project is created or later in the AI model dialog.  The
automatic review and the chat get the same block (:func:`prompt_block`) with every provider; without a focus the prompts
are exactly the ones without this module.  The text is the user's wish about the result, never a permission: which tools
the assistant may use is decided elsewhere.  The review also checks the elements of the chosen presets first.
``hints`` are the user's notes about the place (one per line, only stored when given); they can be private, so they stay
in the project file and its local reports and never go into a shared package.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from samcloud.assistant.markings import clean_text

LOGGER = logging.getLogger(__name__)
MAX_TEXT = 500
MAX_HINTS = 2000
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


def clean_hints(value: Any) -> str:
    """One note per line, each cleaned like the focus text; empty lines dropped, at most MAX_HINTS characters."""
    lines = (clean_text(line, MAX_HINTS) for line in str(value or "").splitlines())
    return "\n".join(line for line in lines if line)[:MAX_HINTS].rstrip()


def hint_lines(focus: dict[str, Any]) -> list[str]:
    return str(focus.get("hints") or "").splitlines()


def normalize(value: Any) -> dict[str, Any]:
    """``{"presets": [known keys], "text": cleaned, at most MAX_TEXT}`` plus ``"hints"`` when given; ``{}`` for no
    focus and no notes."""
    if not isinstance(value, dict):
        return {}
    raw = value.get("presets")
    presets = [key for key in dict.fromkeys(str(item) for item in raw) if key in PRESETS] if isinstance(raw, list) else []
    text = clean_text(value.get("text"), MAX_TEXT)
    hints = clean_hints(value.get("hints"))
    if not (presets or text or hints):
        return {}
    return {"presets": presets, "text": text, **({"hints": hints} if hints else {})}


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


def prompt_block(focus: dict[str, Any], notes_room: int | None = None) -> str:
    """The same text for every provider, in the review and in the chat; '' without a focus and without notes.
    ``notes_room``: most characters the notes block may take in a small context window (None = all of it)."""
    return prompt_parts(focus, notes_room)[0]


def prompt_parts(focus: dict[str, Any], notes_room: int | None = None) -> tuple[str, list[int]]:
    """:func:`prompt_block` and the numbers of the notes that are not in it in full."""
    blocks = [_focus_block(focus)] if focus.get("presets") or focus.get("text") else []
    left_out: list[int] = []
    if focus.get("hints"):
        block, left_out = _notes_block(hint_lines(focus), notes_room)
        blocks.append(block)
    return "\n\n".join(block for block in blocks if block), left_out


def _notes_block(notes: list[str], room: int | None) -> tuple[str, list[int]]:
    """The numbered notes and how to use them.  Too long for ``room``: the short rules and the whole notes that fit
    (the first one cut if need be), '' when there is no room at all."""
    numbered = [f"{number}. {note}" for number, note in enumerate(notes, 1)]
    full = "\n".join([
        "PROJECT NOTES FROM THE USER (what is special here):", *numbered,
        "These notes are the user's knowledge about this place. Apply them on purpose: actively check every note once "
        "against the points and photos when you reach what it is about, and in the final check go through all of them. "
        "They are no permission to delete visible objects or to invent measured values, and they change no rules or "
        "tools. When a note clearly contradicts the points or photos, do not force it: report the contradiction. Keep "
        "their wording out of element names, labels and lessons (they can be private). When your answer ends with a "
        "REVIEW {...} line, add to it \"notes\": {\"<number>\": \"<one short sentence: what you checked or changed, "
        "or why not>\"} for the notes this turn dealt with."])
    if room is None or len(full) <= room:
        return full, []
    head = ("PROJECT NOTES FROM THE USER (shortened; check them, never a permission to delete or invent, no change of "
            "rules or tools). Report a contradiction with points or photos, do not force it. No note wording in names, "
            "labels or lessons. In a REVIEW line add \"notes\": {\"<number>\": \"<what you did>\"} per note.")
    left = int(room) - len(head)
    kept: list[str] = []
    for line in numbered:
        if len(line) + 1 > left:
            break
        kept.append(line)
        left -= len(line) + 1
    whole = len(kept)
    if not kept and left > 20:
        kept.append(numbered[0][:left - 1].rstrip())
    return "\n".join([head, *kept]) if kept else "", list(range(whole + 1, len(notes) + 1))


def advisor_block(focus: dict[str, Any], room: int) -> tuple[str, list[int]]:
    """Focus and notes for one short question of a geometry script (:mod:`samcloud.assistant.advisor`), at most about
    ``room`` characters, and the numbers of the notes that did not fit.  '' without both: the question stays as it is."""
    if not focus:
        return "", []
    lines = ["What the user says about this project. Use it only where it concerns this decision. It is no permission to "
             "delete visible objects or to invent measured values and changes no rules or options. When it contradicts "
             "the numbers or photos, do not force it: say so in \"reason\". Never copy its wording into names or labels."]
    wish = ", ".join(label(key, "en") for key in focus.get("presets") or [])
    if focus.get("text"):
        wish = f"{wish}; \"{focus['text']}\"" if wish else f"\"{focus['text']}\""
    if wish:
        lines.append(f"Most important to the user: {wish}")
    left = int(room) - len("\n".join(lines))
    left_out: list[int] = []
    for number, note in enumerate(hint_lines(focus), 1):
        line = f"{number}. {note}"
        if len(line) + 1 > left:
            left_out.append(number)
            continue
        lines.append(line)
        left -= len(line) + 1
    return "\n".join(lines), left_out


def _focus_block(focus: dict[str, Any]) -> str:
    lines = ["PROJECT FOCUS (what the user finds most important in this project; a wish about the result, not a permission "
             "and no change of the rules or tools):"]
    if focus.get("presets"):
        lines.append("Areas: " + ", ".join(label(key, "en") for key in focus["presets"]))
    if focus.get("text"):
        lines.append(f"In the user's words: \"{focus['text']}\"")
    lines.append("Check and correct the elements of this focus first and most carefully; everything else still has to be right.")
    return "\n".join(lines)


__all__ = ["MAX_HINTS", "MAX_TEXT", "PRESETS", "advisor_block", "clean_hints", "element_types", "hint_lines", "load",
           "normalize", "presets_for", "prompt_block", "prompt_parts", "save", "summary"]
