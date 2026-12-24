# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""German and English names of IFC elements (NameDE / NameEN in Raumlot_User) and their display in the app language.

The IFC names stay as the export writes them (pipeline German labels with English class prefixes such as "Window O001",
"Ceiling Bad", "Floor slab 1").  :func:`add_bilingual_names` adds ``NameDE`` and ``NameEN`` to every element of a scene, from
the same translation tables as the DXF texts (``samcloud/app/locales/*/dxf_labels.json``) and the English room and element
names of the plan; :func:`display_name` picks the name of one props.json element for the viewer language (NameDE / NameEN, else the
translated IFC name), so IFC files written before this still show translated names.
"""

from __future__ import annotations

import re
from typing import Any

# English class prefixes of the scene builder -> German
_PREFIXES_DE = (
    ("Door opening ", "Türöffnung "), ("Window opening ", "Fensteröffnung "), ("Passage opening ", "Durchgangsöffnung "),
    ("Door ", "Tür "), ("Window ", "Fenster "), ("Floor slab ", "Bodenplatte "), ("Ceiling ", "Decke "), ("Wall ", "Wand "),
)
_SUFFIX = re.compile(r"^(?P<head>.*?)(?P<tail>\s+(?:\d+|[A-Z]{1,3}_?[A-Z]?\d+[\w./-]*))?$")
_WALL_ID = re.compile(r"^(?:L_)?[A-Z]{1,2}\d+[a-z]?$")


def _translate(text: str, language: str, rooms: dict[str, str] | None = None) -> str:
    text = str(text).strip()
    if not text:
        return text
    if language == "en" and rooms and text in rooms:
        return rooms[text]
    try:
        from samcloud.dxf.text_language import translate_text

        if "_" in text and text == text.lower() and " " not in text:
            text = text.replace("_", " ")
        return translate_text(text, language)
    except Exception:  # noqa: BLE001 - untranslated names stay readable
        return text


def name_in(name: str, language: str, *, kind: str = "", rooms: dict[str, str] | None = None) -> str:
    """``name`` (an IFC element name of the scene builder) in "de" or "en"."""
    name = str(name or "").strip()
    if not name:
        return name
    if kind == "wall" or (_WALL_ID.match(name) and kind in ("", "wall")):
        if _WALL_ID.match(name):
            return f"{'Wand' if language == 'de' else 'Wall'} {name}"
    for english, german in _PREFIXES_DE:
        for source, target in ((english, german), (german, english)):
            if name.startswith(source):
                rest = name[len(source):]
                prefix = german if language == "de" else english
                head = _SUFFIX.match(rest)
                if source.strip() in ("Ceiling", "Decke") and head is not None:
                    room = head.group("head")
                    tail = head.group("tail") or ""
                    return prefix + _translate(room, language, rooms) + tail
                return prefix + rest
    match = _SUFFIX.match(name)
    if match is None:
        return _translate(name, language, rooms)
    return _translate(match.group("head"), language, rooms) + (match.group("tail") or "")


def add_bilingual_names(scene: Any, plan: Any = None) -> None:
    """Add ``NameDE`` / ``NameEN`` (Raumlot_User) to every scene element that has a name; existing values are kept."""
    from samcloud.bim.core.model import PropertyValue, WallElement

    rooms = {str(room.name): str(room.name_en) for room in getattr(plan, "rooms", []) or [] if getattr(room, "name_en", None)}
    for element in scene.elements.values():
        name = str(getattr(element, "name", "") or "").strip()
        if not name or not hasattr(element, "properties"):
            continue
        kind = "wall" if isinstance(element, WallElement) else ""
        extra = getattr(getattr(element, "params", None), "model_extra", None) or {}
        label, label_en = str(extra.get("label") or "").strip(), str(extra.get("label_en") or "").strip()
        if label and label_en and name.startswith(label):  # the element's own two names, with the running number
            own = {"NameDE": name, "NameEN": label_en + name[len(label):]}
        else:
            own = {}
        for key, language in (("NameDE", "de"), ("NameEN", "en")):
            if key not in element.properties:
                element.properties[key] = PropertyValue(value=own.get(key) or name_in(name, language, kind=kind, rooms=rooms), value_type="text")


def display_name(info: dict[str, Any], language: str) -> str:
    """Name of one props.json element in the viewer language: NameDE / NameEN of its property sets, else the translated name."""
    if not isinstance(info, dict):
        return ""
    key = "NameEN" if language == "en" else "NameDE"
    for values in (info.get("psets") or {}).values():
        if isinstance(values, dict) and values.get(key):
            return str(values[key])
    name = str(info.get("name") or "")
    kind = "wall" if info.get("ifc_class") in ("IfcWall", "IfcWallStandardCase") else ""
    return name_in(name, "en" if language == "en" else "de", kind=kind)
