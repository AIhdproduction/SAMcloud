# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The Definition of Done of the AI review (English, provider-neutral), one line per quality check."""

from __future__ import annotations

from samcloud.assistant.quality.specs import specs_for

_INTRO = {
    "indoor": (
        "DEFINITION OF DONE - indoor storey. Target: a clean floor plan and a clean IFC: every wall right, the interior "
        "architecture right (floor and ceiling everywhere, rooms closed), furniture right, everything labelled right in "
        "German and English. After your review a quality score (0-100) measures these rules:"
    ),
    "outdoor": (
        "DEFINITION OF DONE - outdoor site. Target: a clean site plan and a clean IFC that look right and are built right: "
        "everything that must be labelled is labelled, the ground surface is continuous (the road continues under parked "
        "cars), roofs have straight edges like swissBUILDINGS3D, no phantoms or duplicates. After your review a quality "
        "score (0-100) measures these rules:"
    ),
}

_OUTRO = {
    "indoor": (
        "How to use it: fix the failing checks first (they come with element ids), then look for what the checks cannot "
        "see. The score never justifies invention: change only what points, photos or building logic support. Deleting "
        "real elements, inventing rooms or hiding problems is a regression even if a number improves. What no tool can fix "
        "goes into suggestions."
    ),
    "outdoor": (
        "How to use it: fix the failing checks first (they come with element ids), then look for what the checks cannot "
        "see. The score never justifies invention: change only what points, photos or the DSM support. Deleting real "
        "objects to silence a check is a regression. What no tool can fix (e.g. a surface hole the ops cannot close) goes "
        "into suggestions."
    ),
}


_ALSO = {
    "indoor": (
        "Also part of a clean result (not scored, judge with points and photos):",
        "- walls follow the measured faces with a constant thickness; corners are closed, no wall ends in mid-room",
        "- doors open the plausible way (into the room, not into a wall); windows have sill and head heights",
        "- furniture has the right type and size (bed, wardrobe, kitchen units ...) and stands where the points show it",
        "- built-ins (kitchen, wardrobe fronts) stand against their wall; ceiling objects belong to the ceiling",
    ),
    "outdoor": (
        "Also part of a clean result (not scored, judge with points, photos and the DSM):",
        "- every road, sidewalk and path has the right kind and its own label; curbs follow the road edge without gaps",
        "- curbs are not doubled and do not run through vehicles, buildings or trees",
        "- trees carry height, crown and trunk diameter; manholes sit on the surface",
        "- building heights (eave, ridge) match the DSM; flat roofs are flat, gables have one straight ridge",
        "- fences and site walls are single straight runs along their real line, not zig-zag fragments",
    ),
}


def goal_spec(kind: str, *, compact: bool = False) -> str:
    """The Definition of Done for ``kind`` ("indoor" | "outdoor"): intro, one line per check id, how to use it.

    ``compact`` (small context windows) keeps every check id with its short title only."""
    kind = "outdoor" if str(kind or "").strip().lower() == "outdoor" else "indoor"
    lines = [_INTRO[kind]]
    for item in specs_for(kind):
        if compact:
            lines.append(f"- {item.id}: {item.title_en}")
        else:
            lines.append(f"- {item.id} (weight {item.weight:g}): {item.goal}")
    if not compact:
        lines.extend(_ALSO[kind])
    lines.append(_OUTRO[kind] if not compact else "Fix the failing checks first; never invent without evidence.")
    return "\n".join(lines)


__all__ = ["goal_spec"]
