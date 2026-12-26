# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Findings of the shell check (walls through a stair, holes in the ceiling, open facades, parts in the air) for the review.

:mod:`samcloud.bim.shell_check` measures the model as the IFC shows it; here every finding gets the plan elements it is
about, so the review takes those first and sees the finding beside the object.  Without the check: no findings."""

from __future__ import annotations

import logging
from typing import Any

LOGGER = logging.getLogger(__name__)

REACH_M = 0.6  # elements this close to the place of a finding belong to it
MAX_FINDINGS = 40
TEXTS = {
    "wall_in_stair": "the wall stands in the stair flight ({size} m2 above the treads): shorten, move or turn it so that it ends at the stair",
    "stair_blocked": "walls close the {end} of the stair ({size} m left): what stands there is a door, a door leaf or a wrong piece of wall if the scan shows a way",
    "ceiling_hole": "hole of {size} m2 in the ceiling here: close it (room outline, room heights) unless the scan shows a void",
    "open_edge": "the outer shell is open for {size} m here: a wall is missing or too short (wall_continuation, extend_wall, add_wall "
                 "where the scan shows it), or the room outline is wrong",
    "in_the_air": "the wall starts {size} m above the floor: let it stand on the floor or find out what the scan shows there",
}


def _report(plan: Any) -> dict[str, Any]:
    from samcloud.bim.core.geometry.scene_geometry import compute_scene_geometry
    from samcloud.bim.scene_builder import build_scene
    from samcloud.bim.shell_check import shell_report

    scene = build_scene(plan)
    return shell_report(scene, compute_scene_geometry(scene))


def measure(plan: Any) -> list[dict[str, Any]]:
    """``[{"kind", "ids", "at", "size", "text"}]`` of a plan, worst first per kind; empty without the check or on any error."""
    try:
        findings = list(_report(plan).get("findings") or [])
    except Exception as error:  # noqa: BLE001 - evidence only, the review runs without it
        LOGGER.info("assistant review: shell check unavailable (%s)", type(error).__name__)
        return []
    rows = []
    for item in sorted((item for item in findings if isinstance(item, dict)), key=lambda item: -float(item.get("size") or 0.0)):
        kind = str(item.get("kind") or "")
        if kind not in TEXTS:
            continue
        rows.append({"kind": kind, "ids": _elements(plan, item), "at": item.get("at"), "size": item.get("size"),
                     "text": TEXTS[kind].format(size=item.get("size"), end=item.get("end"))})
    order = {kind: index for index, kind in enumerate(TEXTS)}
    return sorted(rows, key=lambda row: order[row["kind"]])[:MAX_FINDINGS]


def _elements(plan: Any, item: dict[str, Any]) -> list[str]:
    from shapely.geometry import Point

    from samcloud.assistant.edits import _shape_m, find_element

    named = str(item.get("element") or "")
    if named and find_element(plan, named) is not None:
        return [named]
    try:
        place = Point(float(item["at"][0]), float(item["at"][1]))
    except (KeyError, TypeError, ValueError, IndexError):
        return []
    candidates = [*plan.rooms, *(plan.walls if item.get("kind") == "open_edge" else [])]
    near = [(shape.distance(place), element.id) for element in candidates if (shape := _shape_m(plan, element.id)) is not None]
    return [element_id for distance, element_id in sorted(near) if distance <= REACH_M][:4]


def by_element(findings: list[dict[str, Any]]) -> dict[str, list[str]]:
    texts: dict[str, list[str]] = {}
    for finding in findings:
        for element_id in finding["ids"]:
            texts.setdefault(element_id, []).append(f"{finding['text']} (at {finding['at']})")
    return texts


__all__ = ["by_element", "measure"]
