# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Scrubbing of lessons and examples: what is stored and, above all, what is exported into the public repository
carries no project names, paths, user names, addresses or coordinates.

A lesson is a generic rule.  Its text therefore keeps relative sizes ("0.8 m", "30 %") and loses everything that points
at one project: file paths, URLs, e-mail addresses, the user / computer name, project names, coordinates (pairs,
triples and large map coordinates) and real element ids (``W012`` becomes "the wall").  Examples may keep element ids,
because an id such as ``W012`` says nothing outside its project.
"""

from __future__ import annotations

import getpass
import os
import re
from pathlib import Path
from typing import Any, Iterable

MAX_TEXT_CHARS = 320
MAX_EXAMPLE_CHARS = 200
MIN_WORDS = 5

_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|(?<![\w.])/(?=[\w.~-]+/)|~/)[^\s\"'<>|,;)]*")
_URL = re.compile(r"\b(?:https?|ftp|file)://[^\s\"'<>)]+", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_HEX = re.compile(r"\b(?=[0-9a-fA-F]*\d)(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{12,}\b")
_NUMBER = r"-?\d+(?:[.,]\d+)?"
# coordinate tuples: [1.2, 3.4], (1.2, 3.4, 5.6); axis values: "x 1.2", "y=3.4", "E 2683123"
_TUPLE = re.compile(r"[\[(]\s*" + _NUMBER + r"(?:\s*[,;/]\s*" + _NUMBER + r"){1,2}\s*[\])]")
_AXIS = re.compile(r"(?<![\w.])(?:[xyzXYZ]|[EN]|east|north|lat|lon|lng)\s*(?:=|:|≈|~)?\s*" + _NUMBER
                   + r"(?!\s*(?:m\b|cm\b|mm\b|%|°))(?![\w.])", re.IGNORECASE)
_BIG = re.compile(r"(?<![\w.])-?\d{5,}(?:[.,]\d+)?(?![\w.])")  # map coordinates (LV95 / UTM), never a relative size
_INDOOR_ID = re.compile(r"\b([WOFRC])(\d{2,4})\b")
_OUTDOOR_ID = re.compile(r"\b(building|fence|curb|tree|manhole|pavement|site[_-]wall|wall|shrub|vehicle|road)[-_#](\d{1,4})\b",
                         re.IGNORECASE)
_ID_WORDS = {"W": "the wall", "O": "the opening", "F": "the furniture item", "R": "the room", "C": "the ceiling object"}
_SPACES = re.compile(r"\s+")
_SAFE_VALUE = re.compile(r"^[a-z][a-z0-9_]{0,23}$")  # enum-like parameter values (kinds, anchors) may stay in examples
_ELEMENT_ID = re.compile(r"^(?:[A-Z]{1,2}\d{2,4}|[a-z_]+-\d{1,4})$")
_EXAMPLE_LINE = re.compile(r"^([A-Za-z_][\w]*) \{(.*)\}$")
_NUMERIC = re.compile(r"^-?\d+(?:\.\d+)?$")
# generic room-type words (German / English): a room name made only of these says nothing about a person or a project,
# so it may stay in an exported example ("add_room {name_de: Flur, name_en: Hall}"); anything else typed by a user
# ("Zimmer von ...", "...s room") is free text and is dropped
ROOM_WORDS = frozenset("""
flur diele gang korridor eingang windfang vorraum vorplatz entree treppe treppenhaus galerie podest
küche kueche kochen essen esszimmer essküche speisekammer
bad badezimmer dusche duschbad wc toilette gäste gaeste
schlafen schlafzimmer elternzimmer kinderzimmer kind kinder gästezimmer ankleide
wohnen wohnzimmer wohnküche stube zimmer raum
büro buero arbeitszimmer arbeiten atelier bibliothek
abstellraum abstellkammer abstell reduit kammer lager keller kellerraum estrich dachboden
waschküche waschkueche waschraum hauswirtschaft hauswirtschaftsraum hwr technik technikraum heizung heizraum
garage carport balkon terrasse loggia veranda wintergarten sitzplatz
hall hallway corridor entrance entry lobby landing stair stairs staircase stairwell gallery
kitchen kitchenette dining pantry
bath bathroom shower toilet guest powder
bedroom bed master children child kids nursery dressing
living lounge family room
office study studio library work
storage store storeroom closet cupboard utility laundry cellar basement attic loft
technical plant boiler heating garage balcony terrace patio porch conservatory
und and
""".split())
_ROOM_NAME_SPLIT = re.compile(r"[\s/&+,-]+")


def personal_terms() -> list[str]:
    """Names that identify the user or the machine: login, profile folder, computer name (each at least 3 characters)."""
    terms: set[str] = set()
    for name in ("USERNAME", "USER", "LOGNAME", "COMPUTERNAME", "HOSTNAME", "USERDOMAIN"):
        value = str(os.environ.get(name) or "").strip()
        if len(value) >= 3:
            terms.add(value)
    try:
        value = getpass.getuser()
        if len(value) >= 3:
            terms.add(value)
    except Exception:  # noqa: BLE001 - no login name available
        pass
    try:
        value = Path.home().name
        if len(value) >= 3:
            terms.add(value)
    except Exception:  # noqa: BLE001
        pass
    return sorted(terms, key=len, reverse=True)


def _remove_terms(text: str, terms: Iterable[str]) -> str:
    for term in sorted({str(item).strip() for item in terms if str(item or "").strip()}, key=len, reverse=True):
        if len(term) < 3:
            continue
        text = re.sub(r"(?<!\w)" + re.escape(term) + r"(?!\w)", "", text, flags=re.IGNORECASE)
    return text


def scrub_text(text: Any, *, forbidden: Iterable[str] = (), keep_ids: bool = False, limit: int = MAX_TEXT_CHARS) -> str:
    """``text`` without paths, URLs, e-mail addresses, hashes, user / computer names, the ``forbidden`` terms (project
    names), coordinates and, unless ``keep_ids``, real element ids.  Relative sizes with a unit stay."""
    value = _SPACES.sub(" ", str(text or "")).strip()
    value = _URL.sub("", value)
    value = _EMAIL.sub("", value)
    value = _PATH.sub("", value)
    value = _remove_terms(value, [*forbidden, *personal_terms()])
    value = _HEX.sub("", value)
    value = _TUPLE.sub("", value)
    value = _AXIS.sub("", value)
    value = _BIG.sub("", value)
    if not keep_ids:
        value = _INDOOR_ID.sub(lambda match: _ID_WORDS[match.group(1)], value)
        value = _OUTDOOR_ID.sub(lambda match: "the " + match.group(1).lower().replace("_", " ").replace("-", " "), value)
    value = re.sub(r"\(\s*\)|\[\s*\]|\"\s*\"|'\s*'", "", value)
    value = re.sub(r"\s+([,.;:!?])", r"\1", value)
    value = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", value)
    value = _SPACES.sub(" ", value).strip(" ,;:-")
    if len(value) > limit:
        value = value[: limit - 1].rstrip() + "…"
    return value


def is_generic(text: str) -> bool:
    """True when a scrubbed text is still a usable rule (at least :data:`MIN_WORDS` words)."""
    return len(re.findall(r"[^\W\d_]+", str(text or ""))) >= MIN_WORDS


def is_generic_room_name(value: Any) -> bool:
    """True for a short room name made only of generic room-type words (:data:`ROOM_WORDS`) and small numbers, e.g.
    "Flur", "Bad", "Living / Kitchen", "Zimmer 2"; such a name may stay in an exported example."""
    text = str(value or "").strip()
    if not text or len(text) > 40:
        return False
    words = [word for word in _ROOM_NAME_SPLIT.split(text.lower()) if word]
    if not words or not any(word in ROOM_WORDS for word in words):
        return False
    return all(word in ROOM_WORDS or (word.isdigit() and len(word) <= 2) for word in words)


def scrub_example(example: Any, *, forbidden: Iterable[str] = (), strict: bool = False) -> str:
    """One short example line.  A dict is read as an edit operation (``{"op", "target", "params"}``): the operation,
    its target id and the numeric / enum-like parameters stay; free text (names typed by a user) is dropped when
    ``strict`` (the export)."""
    if isinstance(example, dict):
        name = str(example.get("op") or example.get("tool") or example.get("name") or "").strip()
        params = example.get("params")
        if not isinstance(params, dict):
            params = {key: value for key, value in example.items() if key not in ("op", "tool", "name", "target", "reason")}
        parts = []
        target = example.get("target")
        if target:
            parts.append(f"target: {target}")
        for key, value in list(params.items())[:6]:
            if str(key).startswith("_") or key == "reason":
                continue
            if isinstance(value, bool) or isinstance(value, (int, float)):
                parts.append(f"{key}: {round(value, 3) if isinstance(value, float) else value}")
            elif isinstance(value, str) and (_SAFE_VALUE.match(value) or _ELEMENT_ID.match(value)
                                             or is_generic_room_name(value)):
                parts.append(f"{key}: {value}")
            elif isinstance(value, str) and not strict:
                parts.append(f"{key}: {value[:40]}")
        text = f"{name} {{{', '.join(parts)}}}" if name else ", ".join(parts)
    else:
        text = str(example or "")
        match = _EXAMPLE_LINE.match(text.strip()) if strict else None
        if match:  # a stored example line "op {key: value, ...}": keep the numeric / enum-like / id values only
            kept = []
            for pair in match.group(2).split(", "):
                key, _, value = pair.partition(": ")
                value = value.strip()
                if value and (_NUMERIC.match(value) or value in ("True", "False", "true", "false")
                              or _SAFE_VALUE.match(value) or _ELEMENT_ID.match(value) or is_generic_room_name(value)):
                    kept.append(f"{key.strip()}: {value}")
            text = f"{match.group(1)} {{{', '.join(kept)}}}"
    return scrub_text(text, forbidden=forbidden, keep_ids=True, limit=MAX_EXAMPLE_CHARS)


__all__ = ["MAX_EXAMPLE_CHARS", "MAX_TEXT_CHARS", "ROOM_WORDS", "is_generic", "is_generic_room_name", "personal_terms", "scrub_example", "scrub_text"]
