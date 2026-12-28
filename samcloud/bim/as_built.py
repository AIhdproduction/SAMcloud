# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""What the exports build from a plan, against what the plan says.

``plan_model.json`` holds what was measured plus the edits, never what the exporter makes of it: stored edits find their
elements by the geometry they were made on.  What is built (a wall end reaches the next wall, an opening leaves a wall
join) is derived at every export by one function, :func:`samcloud.bim.scene_builder.build_scene`; the 2D DXF and the IFC
are both written from that scene and so show the same elements with the same sizes.

This module reports where that scene departs from the plan, at every export: a size set on purpose by an edit that could not
be built, and any gross departure from a measurement (:func:`samcloud.assistant.export_consistency.grade_built`)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


def edited_elements(project: Path | str, level_key: str) -> set[str]:
    """Ids of the elements the active edits of a level name as their target or have added."""
    from samcloud.dxf.assistant_hooks import read_edits

    found: set[str] = set()
    for edit in read_edits(project, level_key):
        if edit.get("status") != "active":
            continue
        renamed = {str(old): str(new) for old, new in (edit.get("rebased") or {}).items()}
        for op in edit.get("ops") or []:
            if op.get("target"):
                found.add(renamed.get(str(op["target"]), str(op["target"])))
        found |= {str(change.get("element_id")) for change in edit.get("changes") or [] if change.get("change") == "added"}
    return found


def export_deviations(project: Path | str, level_key: str, plan: Any, scene: Any) -> dict[str, Any]:
    """``{"mismatches", "mismatch_count", "adapted", "adapted_count", "texts"}`` of the scene an export is written from.  Never raises."""
    from samcloud.assistant.export_consistency import deviation_texts, model_consistency

    try:
        result = model_consistency(plan, scene=scene, edited=edited_elements(project, level_key))
    except Exception as error:  # noqa: BLE001 - the export stands without the comparison, and says so
        LOGGER.warning("export of level %s: comparison with the plan failed (%s)", level_key, type(error).__name__)
        return {"mismatches": [], "mismatch_count": 0, "adapted": [], "adapted_count": 0,
                "texts": [f"comparison with the plan failed ({type(error).__name__})"]}
    return {**{key: result[key] for key in ("mismatches", "mismatch_count", "adapted", "adapted_count")}, "texts": deviation_texts(result)}


__all__ = ["edited_elements", "export_deviations"]
