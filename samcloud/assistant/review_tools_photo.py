# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Read tools of the indoor review for weak point clouds: ``cloud_quality`` and ``photo_evidence``.

* ``cloud_quality {element_ids?, only_thin?}``: the cloud quality map (:mod:`samcloud.assistant.cloud_quality`): per
  room and plan element density, gaps, noise and ``thin``.  Where it is thin the photos are trusted more.
* ``photo_evidence {kind, box | wall | target}``: measures an object (furniture kind), an opening (door / window /
  passage in ``wall``) or a wall position (``kind: wall``, ``target``) in the photos
  (:mod:`samcloud.assistant.photo_evidence`) and returns an ``evidence_id`` for ``fit_furniture_from_photos``,
  ``refit_wall_from_photos`` and ``add_opening``, together with the cloud quality there and whether
  the photos may replace the point evidence.

Both only read (the turn's proposal plan, the cloud, the realism state's label rasters): no images are produced, so the
privacy blur of the photo tools is unaffected.
"""

from __future__ import annotations

import json
from typing import Any

CLOUD_QUALITY_SCHEMA = {
    "type": "object",
    "properties": {
        "element_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 40},
        "only_thin": {"type": "boolean"},
    },
    "additionalProperties": False,
}
_BOX = {
    "type": "object",
    "properties": {"x": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                   "y": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                   "z": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}},
    "required": ["x", "y"],
}


def _evidence_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "description": "furniture kind (+box), door / window / passage (+wall) or wall "
                                                      "(+target)"},
            "box": _BOX,
            "wall": {"type": "string"},
            "center": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
            "width_m": {"type": "number"},
            "target": {"type": "string"},
        },
        "required": ["kind"],
        "additionalProperties": False,
    }


CLOUD_QUALITY_DESCRIPTION = ("Cloud quality per room / element: density, gaps, wall noise, thin. Thin: trust the "
                             "photos; dense: the points decide.")
PHOTO_EVIDENCE_DESCRIPTION = ("Measure an object, opening or wall offset in 2+ photos; returns evidence_id (for the "
                              "photo edit ops), size / position and whether it may replace the points (thin cloud).")


def _storey_m(plan: Any) -> float:
    from samcloud.assistant.cloud_quality import _storey_m as storey

    return storey(plan)


def _cloud_quality_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.cloud_quality import quality_map
    from samcloud.assistant.tools import ToolResult, _error, to_json

    cloud = ctx.cloud_or_none()
    if cloud is None:
        return _error("No project point cloud: the quality map needs it.", "assistant.edit.cloud_required", {"kind": "-"})
    ids = [str(value) for value in (arguments.get("element_ids") or []) if str(value).strip()]
    only_thin = bool(arguments.get("only_thin"))
    result: dict[str, Any] = {}
    for rows in (60, 25, 10):  # keep the answer inside the result budget (to_json would cut it into a preview)
        result = quality_map(cloud, ctx.proposal.plan, element_ids=ids or None, only_thin=only_thin, max_rows=rows)
        text = to_json(result)
        if not text.startswith('{"truncated"'):
            return ToolResult(text)
    return ToolResult(to_json({"summary": result.get("summary"), "note": result.get("note")}))


def photo_evidence_for(ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    """The measurement of one ``photo_evidence`` call (registered, with ``id``), or ``{"error": ...}``."""
    from samcloud.assistant import photo_evidence
    from samcloud.assistant.cloud_quality import box_quality, wall_quality
    from samcloud.assistant.edits import find_element
    from samcloud.assistant.evidence import photo_box, resolve_kind

    plan = ctx.proposal.plan
    kind = str(arguments.get("kind") or "").strip().lower()
    domain_kind = str(getattr(getattr(ctx, "domain", None), "kind", "") or "indoor")
    source = photo_evidence.source_for(ctx.project, ctx.level_id, plan, "outdoor" if domain_kind == "outdoor" else "indoor")
    cloud = ctx.cloud_or_none()
    if kind == "wall":
        target = str(arguments.get("target") or arguments.get("wall") or "")
        found = find_element(plan, target)
        if found is None or found[0] != "wall":
            return {"error": f"there is no wall {target!r}"}
        evidence = photo_evidence.wall_offset_evidence(source, plan, target)
        quality = wall_quality(cloud, plan, found[1]) if cloud is not None else {"thin": True, "reason": "no point cloud"}
        evidence["cloud"] = quality
        evidence["replaces_point_evidence"] = bool(quality.get("thin"))
        evidence["id"] = photo_evidence.register(evidence)
        if evidence.get("ok"):
            evidence["next"] = {"op": "refit_wall_from_photos", "target": target, "evidence_id": evidence["id"]}
        return evidence
    if kind in photo_evidence.OPENING_CLASSES:
        wall_id = str(arguments.get("wall") or "")
        found = find_element(plan, wall_id)
        if found is None or found[0] != "wall":
            return {"error": f"an opening needs its host wall: there is no wall {wall_id!r}"}
        center = arguments.get("center")
        box = photo_evidence.opening_box(plan, found[1], center=center if isinstance(center, list) else None,
                                         width_m=arguments.get("width_m"))
        evidence = photo_evidence.measure_object(source, box, photo_evidence.OPENING_CLASSES[kind], kind=kind,
                                                 storey_m=_storey_m(plan), standing=False, use_depth=False,
                                                 refine=False)
        evidence["wall"] = wall_id
        along = photo_evidence.opening_along_wall(plan, found[1], evidence) if evidence.get("footprint_m") else None
        if along is not None:
            evidence["along_wall"] = along
        quality = wall_quality(cloud, plan, found[1]) if cloud is not None else {"thin": True, "reason": "no point cloud"}
    else:
        spec = resolve_kind(kind)
        if spec is None:
            return {"error": f"unknown kind {kind!r}"}
        box = arguments.get("box")
        if not isinstance(box, dict):
            return {"error": "a furniture kind needs a search box {x, y}"}
        evidence = photo_evidence.measure_object(source, box, spec.classes, kind=spec.key, storey_m=_storey_m(plan),
                                                 standing=spec.default_z_m is None)
        region = photo_box(evidence, box)
        quality = box_quality(cloud, region) if cloud is not None else {"thin": True, "reason": "no point cloud"}
    evidence["cloud"] = quality
    evidence["replaces_point_evidence"] = bool(quality.get("thin"))
    evidence["id"] = photo_evidence.register(evidence)
    if evidence.get("ok"):
        if kind in photo_evidence.OPENING_CLASSES:
            evidence["next"] = {"op": "add_opening", "wall": evidence["wall"], "kind": kind, "evidence_id": evidence["id"]}
        else:
            evidence["next"] = {"op": "fit_furniture_from_photos", "evidence_id": evidence["id"]}
    return evidence


def _photo_evidence_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant import photo_evidence
    from samcloud.assistant.tools import ToolResult, _error, to_json

    try:
        evidence = photo_evidence_for(ctx, dict(arguments or {}))
    except ValueError as error:  # malformed box
        return _error(str(error), "assistant.edit.bad_params", {"param": "box"})
    if "error" in evidence and "id" not in evidence:
        return _error(str(evidence["error"]), "assistant.edit.bad_params", {"param": "kind"})
    stats = getattr(ctx, "stats", None)
    if isinstance(stats, dict):
        stats["photo_evidence"] = int(stats.get("photo_evidence", 0)) + 1
    return ToolResult(to_json(photo_evidence.compact(evidence)))


def photo_read_tools() -> list[Any]:
    """``cloud_quality`` and ``photo_evidence`` as :class:`~samcloud.assistant.domains.base.ToolDef` (indoor, full)."""
    from samcloud.assistant.domains.base import ToolDef

    return [
        ToolDef("cloud_quality", CLOUD_QUALITY_DESCRIPTION, json.loads(json.dumps(CLOUD_QUALITY_SCHEMA)),
                _cloud_quality_handler, "read"),
        ToolDef("photo_evidence", PHOTO_EVIDENCE_DESCRIPTION, _evidence_schema(), _photo_evidence_handler, "read"),
    ]


__all__ = ["photo_evidence_for", "photo_read_tools"]
